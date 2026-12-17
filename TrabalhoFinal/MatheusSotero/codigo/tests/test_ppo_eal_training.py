"""Tests for PPO-EAL optimization, imitation pretraining, and MMC training."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import math
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from MMCEnv import ClassicalMMCController, MMCEnv
from ppo_eal_training import (
    LagrangianMultiplierManager,
    PPOEALLoss,
    PPOEALTrainer,
    behavior_cloning_accuracy,
    collect_dataset,
    evaluate_policy,
    format_duration,
    greedy_action,
    train_behavior_cloning,
)
from main import (
    EVALUATION_RECOVERY_C1_MARGIN,
    PPO_HYPERPARAMETERS,
    RandomizedPhaseReference,
    actor_architecture_metadata,
    build_actor,
    create_training_env,
    enabled_costs,
    load_actor_from_checkpoint,
    load_pretrained_networks,
    set_random_seed,
    summarize_evaluation,
)
from ppo_eal_networks import (
    AutoencoderActor,
    AutoencoderActorBackbone,
    FlexibleActor,
    MLPActorBackbone,
    UnifiedCritics,
    set_observation_statistics,
)
from tests.validate_latest_mmc_agent import get_num_phases


TEST_HYPERPARAMETERS = {
    "actor_depth": 2,
    "actor_width": 32,
    "actor_learning_rate": 1e-4,
    "actor_activation": torch.nn.ReLU,
    "critic_depth": 2,
    "critic_width": 16,
    "critic_learning_rate": 1e-3,
    "critic_activation": torch.nn.ReLU,
    "lambda_initial_value": 0.0,
    "lambda_learning_rate": 1e-2,
    "lambda_momentum": 0.1,
    "cost_tolerances": (0.1, 0.1),
    "beta_penalty": 1.0,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ppo_clip_epsilon": 0.2,
    "advantage_norm_epsilon": 1e-8,
    "entropy_coefficient": 1e-3,
    "target_kl": 0.03,
    "rollout_steps": 1,
    "ppo_epochs": 1,
    "minibatch_size": 1,
}


def test_hyperparameters(**overrides):
    """Return small PPO settings for fast training tests."""
    hyperparameters = dict(TEST_HYPERPARAMETERS)
    hyperparameters.update(overrides)
    return hyperparameters


class PPOEALTrainingTests(unittest.TestCase):
    """Verify dual ascent and a complete small training iteration."""

    def test_seed_reproduces_network_initialization(self):
        """Initialize identical network weights when resetting the seed."""
        set_random_seed(123)
        first_weights = torch.nn.Linear(4, 3).weight.detach().clone()

        set_random_seed(123)
        second_weights = torch.nn.Linear(4, 3).weight.detach().clone()

        self.assertTrue(torch.equal(first_weights, second_weights))

    def test_training_environment_episode_matches_rollout_length(self):
        """Set each training simulation to exactly one PPO rollout."""
        environment = create_training_env()

        self.assertEqual(
            environment.episode_steps,
            PPO_HYPERPARAMETERS["rollout_steps"],
        )
        self.assertEqual(
            environment.episode_duration,
            PPO_HYPERPARAMETERS["rollout_steps"]
            * environment.control_interval,
        )

    def test_pretrained_network_weights_load_for_matching_environment(self):
        """Load actor and critic weights when dimensions match."""
        environment = MMCEnv(
            num_phases=1,
            control_substeps=1,
            episode_duration=1e-6,
        )
        actor_arguments = (
            environment.action_space.nvec.size,
            MLPActorBackbone(
                environment.observation_space.shape[0],
                hidden_dims=[32, 32],
                activation_fn=torch.nn.ReLU,
            ),
        )
        source_actor = FlexibleActor(*actor_arguments)
        target_actor = FlexibleActor(
            environment.action_space.nvec.size,
            MLPActorBackbone(
                environment.observation_space.shape[0],
                hidden_dims=[32, 32],
                activation_fn=torch.nn.ReLU,
            ),
        )
        critic_arguments = (
            environment.observation_space.shape[0],
            [16, 16],
            torch.nn.ReLU,
        )
        source_critics = UnifiedCritics(*critic_arguments)
        target_critics = UnifiedCritics(*critic_arguments)
        checkpoint = {
            "num_phases": environment.num_phases,
            "observation_dim": environment.observation_space.shape[0],
            "num_submodules": environment.action_space.nvec.size,
            "actor": source_actor.state_dict(),
            "critics": source_critics.state_dict(),
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "pretrained.pt"
            torch.save(checkpoint, checkpoint_path)
            load_pretrained_networks(
                target_actor, target_critics, checkpoint_path, environment
            )

        for name, value in source_actor.state_dict().items():
            self.assertTrue(torch.equal(value, target_actor.state_dict()[name]))
        for name, value in source_critics.state_dict().items():
            self.assertTrue(
                torch.equal(value, target_critics.state_dict()[name])
            )

    def test_default_training_enables_both_constraint_costs(self):
        """Enable both ripple and circulating-current constraints."""
        self.assertEqual(enabled_costs(), (True, True))

    def test_lagrange_update_uses_violation_and_cost_change(self):
        """Apply the projected update with the specified derivative term."""
        manager = LagrangianMultiplierManager(
            num_constraints=2,
            init_val=1.0,
            lr=0.5,
            kd=0.2,
            tolerances=[0.1, 0.2],
            enabled_costs=(True, True),
        )

        updated = manager.update([0.3, 0.1])

        self.assertAlmostEqual(updated[0], 1.13, places=6)
        self.assertAlmostEqual(updated[1], 0.96, places=6)

    def test_disabled_cost_is_excluded_from_dual_and_actor_updates(self):
        """Keep disabled costs out of the dual and exact-penalty objectives."""
        manager = LagrangianMultiplierManager(
            num_constraints=2,
            init_val=1.0,
            lr=0.5,
            kd=0.1,
            tolerances=[0.1, 0.1],
            enabled_costs=(False, True),
        )
        updated = manager.update([1.0, 0.3])

        self.assertEqual(updated[0], 0.0)
        self.assertGreater(updated[1], 1.0)

        loss_function = PPOEALLoss(
            clip_eps=0.2,
            beta=1.0,
            enabled_costs=(False, True),
        )
        log_probabilities = torch.zeros(1)
        lambdas = [0.0, 0.0]
        first_loss, _ = loss_function(
            log_probabilities,
            log_probabilities,
            torch.tensor([[0.0, 1.0, 0.0]]),
            lambdas,
        )
        second_loss, _ = loss_function(
            log_probabilities,
            log_probabilities,
            torch.tensor([[0.0, 100.0, 0.0]]),
            lambdas,
        )

        self.assertEqual(float(first_loss), float(second_loss))

    def test_trainer_accepts_fixed_and_time_dependent_references(self):
        """Store arbitrary three-phase references and evaluate time signals."""
        environment = MMCEnv(control_substeps=1, episode_duration=3e-6)
        fixed_trainer = PPOEALTrainer(
            env=environment,
            hyperparameters=test_hyperparameters(),
            enabled_costs=(True, True),
            current_reference=[100.0, -50.0, -50.0],
        )

        fixed_reference = fixed_trainer._reference_at(0.001)

        self.assertTrue((fixed_reference == [100.0, -50.0, -50.0]).all())

        sinusoidal_trainer = PPOEALTrainer(
            env=environment,
            hyperparameters=test_hyperparameters(),
            enabled_costs=(True, True),
            current_reference=lambda time: [
                100.0 * math.sin(time),
                100.0 * math.sin(time - 2.09439510239),
                100.0 * math.sin(time + 2.09439510239),
            ],
        )

        time_reference = sinusoidal_trainer._reference_at(0.25)

        self.assertEqual(time_reference.shape, (3,))

    def test_actor_optimizer_uses_configured_weight_decay(self):
        """Apply the configured weight decay to the PPO actor optimizer."""
        environment = MMCEnv(control_substeps=1, episode_duration=1e-6)
        trainer = PPOEALTrainer(
            env=environment,
            hyperparameters=test_hyperparameters(weight_decay=0.01),
            enabled_costs=(True, True),
        )

        self.assertEqual(
            trainer.actor_optimizer.param_groups[0]["weight_decay"],
            0.01,
        )

    def test_trainer_rejects_negative_weight_decay(self):
        """Reject negative weight decay values in PPO settings."""
        environment = MMCEnv(control_substeps=1, episode_duration=1e-6)

        with self.assertRaisesRegex(ValueError, "weight_decay"):
            PPOEALTrainer(
                env=environment,
                hyperparameters=test_hyperparameters(weight_decay=-0.01),
                enabled_costs=(True, True),
            )

    def test_randomized_reference_samples_parameters_within_ranges(self):
        """Sample bounded reference parameters and generate the expected wave."""
        reference = RandomizedPhaseReference(
            num_phases=1,
            amplitude_range=(20.0, 40.0),
            frequency_range=(10.0, 1000.0),
            phase_range=(-np.pi, np.pi),
            random_generator=np.random.default_rng(7),
        )

        with self.assertRaises(RuntimeError):
            reference(0.0)
        reference.reset_episode()

        self.assertGreaterEqual(reference.amplitude, 20.0)
        self.assertLess(reference.amplitude, 40.0)
        self.assertGreaterEqual(reference.frequency, 10.0)
        self.assertLess(reference.frequency, 1000.0)
        self.assertGreaterEqual(reference.phase, -np.pi)
        self.assertLess(reference.phase, np.pi)
        expected = reference.amplitude * np.sin(
            2 * np.pi * reference.frequency * 0.01 + reference.phase
        )
        self.assertAlmostEqual(reference(0.01)[0], expected)

        lower_decade_count = 0
        sample_count = 10000
        for _ in range(sample_count):
            reference.reset_episode()
            if reference.frequency < 100.0:
                lower_decade_count += 1
        self.assertAlmostEqual(
            lower_decade_count / sample_count, 0.5, delta=0.02
        )

    def test_trainer_resamples_reference_at_each_episode_reset(self):
        """Invoke a callable reference's reset hook once per environment reset."""
        class EpisodeReference:
            """Return a distinct constant reference for each reset episode."""

            def __init__(self):
                """Start before the first episode."""
                self.episode = 0

            def reset_episode(self):
                """Advance the reference to the next episode value."""
                self.episode += 1

            def __call__(self, time):
                """Return the active episode value for every phase."""
                return np.full(3, self.episode, dtype=float)

        reference = EpisodeReference()
        trainer = PPOEALTrainer(
            env=MMCEnv(control_substeps=1),
            hyperparameters=test_hyperparameters(),
            enabled_costs=(True, True),
            current_reference=reference,
        )

        trainer._reset_environment()
        self.assertTrue(np.array_equal(trainer.env._current_reference, [1, 1, 1]))
        self.assertTrue(np.array_equal(trainer._reference_at(0.01), [1, 1, 1]))
        trainer._reset_environment()
        self.assertTrue(np.array_equal(trainer.env._current_reference, [2, 2, 2]))

    def test_trainer_logs_randomized_reference_at_episode_start(self):
        """Log the sampled amplitude, frequency, and phase on each reset."""
        reference = RandomizedPhaseReference(
            num_phases=1,
            amplitude_range=(20.0, 40.0),
            frequency_range=(10.0, 1000.0),
            phase_range=(0.0, 2 * np.pi),
            random_generator=np.random.default_rng(23),
        )
        trainer = PPOEALTrainer(
            env=MMCEnv(num_phases=1, control_substeps=1),
            hyperparameters=test_hyperparameters(),
            enabled_costs=(True, True),
            current_reference=reference,
        )

        output = StringIO()
        with redirect_stdout(output):
            trainer._reset_environment()
            trainer._reset_environment()

        log_lines = output.getvalue().splitlines()
        self.assertEqual(len(log_lines), 2)
        self.assertIn("Episódio de simulação 1", log_lines[0])
        self.assertIn("Episódio de simulação 2", log_lines[1])
        for log_line in log_lines:
            self.assertIn("Amplitude sorteada:", log_line)
            self.assertIn("Frequência sorteada:", log_line)
            self.assertIn("Fase sorteada:", log_line)

    def test_validator_accepts_both_observation_layouts(self):
        """Accept current and legacy checkpoint observation dimensions."""
        model_path = Path("ppo_eal_mmc_monofasico.pt")
        for include_reference, observation_dim in ((True, 23), (False, 22)):
            checkpoint = {
                "num_phases": 1,
                "num_submodules": 20,
                "observation_dim": observation_dim,
                "include_current_reference_in_observation": include_reference,
            }
            self.assertEqual(get_num_phases(checkpoint, model_path), 1)

        for observation_dim in (22, 23):
            checkpoint = {
                "num_phases": 1,
                "num_submodules": 20,
                "observation_dim": observation_dim,
            }
            self.assertEqual(get_num_phases(checkpoint, model_path), 1)

        invalid_checkpoint = {
            "num_phases": 1,
            "num_submodules": 20,
            "observation_dim": 23,
            "include_current_reference_in_observation": False,
        }
        with self.assertRaises(ValueError):
            get_num_phases(invalid_checkpoint, model_path)

    def test_single_phase_environment_and_trainer(self):
        """Run a monophase solver step and a one-transition PPO update."""
        environment = MMCEnv(
            num_phases=1, control_substeps=1, episode_duration=3e-6
        )
        trainer = PPOEALTrainer(
            env=environment,
            hyperparameters=test_hyperparameters(),
            enabled_costs=(True, True),
            current_reference=[100.0],
        )

        observation, _ = environment.reset()
        self.assertEqual(observation.shape, (23,))
        self.assertEqual(environment.action_space.nvec.size, 20)
        self.assertEqual(trainer._reference_at(0.0).shape, (1,))

        metrics = trainer.train_iteration(
            rollout_log_interval=0, minibatch_log_interval=0
        )

        self.assertTrue(all(value == value for value in metrics.values()))
        self.assertEqual(trainer.buffer.states.shape[1], 23)

    def test_reference_can_be_omitted_from_observation(self):
        """Retain error and measurements while omitting the reference block."""
        environment = MMCEnv(
            num_phases=1,
            control_substeps=1,
            include_current_reference_in_observation=False,
        )

        observation, _ = environment.reset(
            options={"current_reference": [65.0]}
        )

        self.assertEqual(environment.observation_space.shape, (22,))
        self.assertEqual(observation.shape, (22,))
        self.assertAlmostEqual(
            observation[0], 65.0 / environment.current_base
        )
        self.assertEqual(observation[1], 0.0)
        self.assertTrue(
            torch.allclose(
                torch.as_tensor(observation[2:]), torch.ones(20)
            )
        )

    def test_solver_snapshot_restores_different_phase_count(self):
        """Restore solver indexing when alternating mono/triphase envs."""
        single_phase_env = MMCEnv(num_phases=1, control_substeps=1)
        three_phase_env = MMCEnv(num_phases=3, control_substeps=1)
        single_phase_env.reset()
        three_phase_env.reset()

        _, _, _, _, info = single_phase_env.step(
            [1] * single_phase_env.num_cells
        )

        self.assertEqual(info["phase_outputs"].shape, (1, 8))

    def test_training_checkpoint_records_phase_configuration(self):
        """Store phase count and dependent dimensions in each checkpoint."""
        environment = MMCEnv(
            num_phases=1,
            control_substeps=1,
            include_current_reference_in_observation=False,
        )
        trainer = PPOEALTrainer(
            env=environment,
            hyperparameters=test_hyperparameters(),
            enabled_costs=(True, True),
        )

        with tempfile.TemporaryDirectory() as checkpoint_directory:
            trainer._save_checkpoint(
                checkpoint_directory, episode=1, mean_reward=-12.5
            )
            checkpoint_path = (
                Path(checkpoint_directory) / "ppo_eal_iteration_0001.pt"
            )
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )

        self.assertEqual(checkpoint["num_phases"], 1)
        self.assertEqual(checkpoint["rollout_reward"], -12.5)
        self.assertEqual(checkpoint["observation_dim"], 22)
        self.assertFalse(
            checkpoint["include_current_reference_in_observation"]
        )
        self.assertEqual(checkpoint["num_submodules"], 20)

    def test_training_iteration_updates_actor_and_critics(self):
        """Run rollout collection and PPO-EAL updates against MMCEnv."""
        environment = MMCEnv(control_substeps=1, episode_duration=2e-6)
        trainer = PPOEALTrainer(
            env=environment,
            hyperparameters=test_hyperparameters(
                rollout_steps=2, ppo_epochs=2, minibatch_size=2
            ),
            enabled_costs=(True, True),
            current_reference=RandomizedPhaseReference(
                num_phases=3,
                amplitude_range=(1.0, 2.0),
                frequency_range=(1.0, 2.0),
                phase_range=(0.0, 1.0),
                random_generator=np.random.default_rng(42),
            ),
        )

        output = StringIO()
        with tempfile.TemporaryDirectory() as checkpoint_directory:
            with (
                redirect_stdout(output),
                patch.object(
                    trainer.eal_loss,
                    "forward",
                    wraps=trainer.eal_loss.forward,
                ) as loss_forward,
            ):
                history = trainer.train(
                    episodes=2,
                    checkpoint_dir=checkpoint_directory,
                    checkpoint_interval=1,
                    log_interval=0,
                    rollout_log_interval=1,
                    minibatch_log_interval=1,
                )

            checkpoint = torch.load(
                Path(checkpoint_directory) / "ppo_eal_iteration_0002.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(
                checkpoint["rollout_reward"], history[-1]["rollout_reward"]
            )

        self.assertEqual(len(loss_forward.call_args_list), 4)
        for loss_call in loss_forward.call_args_list:
            torch.testing.assert_close(
                loss_call.args[2].mean(dim=0),
                torch.zeros(3),
                atol=1e-6,
                rtol=0,
            )
        self.assertEqual(trainer.buffer.position, 2)
        self.assertEqual(len(history), 2)
        self.assertEqual(environment._step_count, 2)
        self.assertEqual(environment._simulation_time, 2e-6)
        self.assertIn("Iteração PPO 1/2 iniciada", output.getvalue())
        self.assertIn("Iteração PPO 2/2 iniciada", output.getvalue())
        self.assertNotIn("Episódio 1/2 iniciado", output.getvalue())
        self.assertLess(
            output.getvalue().index("Rollout: 2/2"),
            output.getvalue().index("Episódio de simulação 2"),
        )
        self.assertLess(
            output.getvalue().index("Iteração PPO 1/2 | PPO epoch 2/2"),
            output.getvalue().index("Iteração PPO 2/2 iniciada"),
        )
        self.assertLess(
            output.getvalue().index("Iteração PPO 2/2 iniciada"),
            output.getvalue().index("Episódio de simulação 2"),
        )
        self.assertLess(
            output.getvalue().index("Episódio de simulação 2"),
            output.getvalue().index("Iteração PPO 2/2 | Rollout: 1/2"),
        )
        self.assertNotIn("Episódio de simulação 3", output.getvalue())
        self.assertTrue(all(value == value for value in history[0].values()))
        self.assertGreaterEqual(history[0]["lambda_1"], 0.0)
        self.assertGreaterEqual(history[0]["lambda_2"], 0.0)
        self.assertGreater(history[0]["entropy"], 0.0)
        self.assertGreaterEqual(history[0]["approx_kl"], 0.0)
        self.assertFalse(history[0]["kl_early_stopped"])

    def test_target_kl_stops_remaining_ppo_epochs(self):
        """Stop actor/critic updates when joint policy KL exceeds its target."""
        set_random_seed(17)
        environment = MMCEnv(
            num_phases=1, control_substeps=1, episode_duration=2e-6
        )
        trainer = PPOEALTrainer(
            env=environment,
            hyperparameters=test_hyperparameters(
                actor_learning_rate=0.05,
                rollout_steps=2,
                ppo_epochs=4,
                minibatch_size=2,
                target_kl=1e-12,
            ),
            enabled_costs=(False, False),
            current_reference=[50.0],
        )

        with patch.object(
            trainer.eal_loss,
            "forward",
            wraps=trainer.eal_loss.forward,
        ) as loss_forward:
            metrics = trainer.train_iteration(
                rollout_log_interval=0,
                minibatch_log_interval=0,
            )

        self.assertTrue(metrics["kl_early_stopped"])
        self.assertGreater(metrics["approx_kl"], 1e-12)
        self.assertLess(loss_forward.call_count, trainer.ppo_epochs)


def plant_env(duration=0.05, **overrides):
    """Return a single-phase environment with the project plant values.

    Args:
        duration: Episode duration in seconds.
        **overrides: ``MMCEnv`` keyword arguments that replace the defaults.

    Returns:
        Configured ``MMCEnv`` instance.
    """
    settings = {
        "time_step": 50e-6,
        "control_substeps": 1,
        "episode_duration": duration,
        "num_submodules_per_arm": 10,
        "dc_link_voltage": 8e3,
        "capacitance": 1e-2,
        "arm_resistance": 0.01,
        "arm_inductance": 5e-3,
        "filter_resistance": 20.0,
        "filter_inductance": 20e-3,
        "current_base": 100.0,
        "voltage_base": 800.0,
        "voltage_ripple_limit": 0.04,
        "circulating_current_limit_pu": 0.04,
        "num_phases": 1,
        "include_reference_quadrature_in_observation": True,
        "include_arm_currents_in_observation": True,
        "include_capacitor_voltage_ranks_in_observation": True,
        "capacitor_voltage_deviation_scale": 10.0,
    }
    settings.update(overrides)
    return MMCEnv(**settings)


class SineReference:
    """Fixed sinusoidal reference with quadrature, for tests."""

    def __init__(self, amplitude, phase=0.0, frequency=60.0):
        """Store the reference parameters.

        Args:
            amplitude: Peak current in amperes.
            phase: Phase in radians.
            frequency: Frequency in hertz.
        """
        self.amplitude = amplitude
        self.phase = phase
        self.frequency = frequency

    def __call__(self, time):
        """Return the reference.

        Args:
            time: Simulation time in seconds.

        Returns:
            One-element array with the reference in amperes.
        """
        angle = 2 * math.pi * self.frequency * time + self.phase
        return np.array([self.amplitude * math.sin(angle)])

    def quadrature(self, time):
        """Return the reference shifted by +90 degrees.

        Args:
            time: Simulation time in seconds.

        Returns:
            One-element array with the quadrature reference in amperes.
        """
        angle = 2 * math.pi * self.frequency * time + self.phase
        return np.array([self.amplitude * math.cos(angle)])


class ExtendedObservationTests(unittest.TestCase):
    """Verify the optional observation blocks and the initial-state options."""

    def test_extended_observation_layout(self):
        """Place every optional block in the documented order."""
        env = plant_env()
        self.assertEqual(env.observation_space.shape, (46,))
        voltages = 800.0 * (1.0 + 0.01 * np.arange(20) / 20.0)
        observation, _ = env.reset(
            options={
                "current_reference": [30.0],
                "current_reference_quadrature": [-40.0],
                "initial_capacitor_voltages": voltages,
            }
        )
        self.assertEqual(observation.shape, (46,))
        self.assertAlmostEqual(observation[0], 0.30, places=6)
        self.assertAlmostEqual(observation[1], 0.30, places=6)
        self.assertAlmostEqual(observation[2], -0.40, places=6)
        np.testing.assert_allclose(observation[3:6], 0.0)
        np.testing.assert_allclose(
            observation[6:26], (voltages / 800.0 - 1.0) * 10.0, rtol=1e-5
        )
        ranks = observation[26:46].reshape(2, 10)
        for arm_ranks in ranks:
            np.testing.assert_allclose(
                np.sort(arm_ranks), np.arange(10) / 9.0, atol=1e-6
            )
        np.testing.assert_allclose(ranks[0], np.arange(10) / 9.0, atol=1e-6)

    def test_legacy_layout_is_unchanged_by_default(self):
        """Keep the original 23-feature observation when flags are off."""
        env = MMCEnv(num_phases=1, control_substeps=1)
        observation, _ = env.reset(options={"current_reference": [65.0]})
        self.assertEqual(observation.shape, (23,))
        np.testing.assert_allclose(observation[3:], 1.0)

    def test_initial_capacitor_voltages_are_randomized_within_bounds(self):
        """Respect the spread and arm offset, reproducibly for a seed."""
        env = plant_env(
            initial_capacitor_voltage_spread=0.03,
            initial_arm_voltage_offset=0.05,
        )
        env.reset(seed=7)
        first = env.get_measurements()["capacitor_voltages"]
        env.reset(seed=7)
        second = env.get_measurements()["capacitor_voltages"]
        np.testing.assert_allclose(first, second)
        self.assertTrue(np.all(np.abs(first / 800.0 - 1.0) <= 0.08 + 1e-12))
        self.assertGreater(np.ptp(first), 0.0)

    def test_invalid_initial_spread_is_rejected(self):
        """Reject a spread plus offset that could reach zero volts."""
        with self.assertRaises(ValueError):
            plant_env(
                initial_capacitor_voltage_spread=0.6,
                initial_arm_voltage_offset=0.5,
            )


class ExpertControllerTests(unittest.TestCase):
    """Verify the sorting rule and the closed-loop behavior of the expert."""

    def test_sorting_follows_the_arm_current_sign(self):
        """Insert the lowest capacitors when charging, highest otherwise."""
        voltages = np.array([805.0, 795.0, 801.0, 790.0, 810.0])
        charging = ClassicalMMCController._sorted_states(voltages, 2, 10.0)
        discharging = ClassicalMMCController._sorted_states(voltages, 2, -10.0)
        inverse = ClassicalMMCController._sorted_states(voltages, -1, -10.0)
        np.testing.assert_array_equal(charging, [0, 1, 0, 1, 0])
        np.testing.assert_array_equal(discharging, [1, 0, 0, 0, 1])
        np.testing.assert_array_equal(inverse, [0, 0, 0, -1, 0])

    def test_expert_tracks_the_reference_and_balances_capacitors(self):
        """Track 100 A with sub-ampere error and keep the capacitors in band."""
        env = plant_env(duration=0.1, initial_capacitor_voltage_spread=0.03)
        expert = ClassicalMMCController.from_env(env)
        metrics = evaluate_policy(
            env,
            SineReference(100.0, phase=1.0),
            lambda _observation, active_env: expert.act(
                active_env.get_measurements()
            ),
            seed=3,
        )
        self.assertLess(metrics["steady_rms_tracking_error"], 2.0)
        self.assertLess(metrics["steady_max_voltage_deviation"], 0.03)
        self.assertGreater(metrics["steady_mean_circulating_current"], 8.0)
        self.assertLess(metrics["steady_mean_circulating_current"], 17.0)


class ImitationTests(unittest.TestCase):
    """Verify the imitation utilities and the observation normalizer."""

    def test_autoencoder_actor_architecture_is_restored_from_checkpoint(self):
        """Reload autoencoder metadata and preserve legacy MLP checkpoint loading."""
        env = plant_env(duration=2 * 50e-6)
        hyperparameters = test_hyperparameters()
        actor = build_actor(
            env.observation_space.shape[0],
            env.action_space.nvec.size,
            hyperparameters,
            normalize=True,
            autoencoder_settings={"enabled": True, "latent_dim": 5},
            classifier_settings={"depth": 1, "width": 7},
        )
        checkpoint = {
            "ppo_hyperparameters": hyperparameters,
            "normalize_observations": True,
            "actor_architecture": actor_architecture_metadata(actor),
            "actor": actor.state_dict(),
        }

        restored_actor = load_actor_from_checkpoint(checkpoint, env)
        legacy_actor = build_actor(
            env.observation_space.shape[0],
            env.action_space.nvec.size,
            hyperparameters,
            normalize=False,
            autoencoder_settings={"enabled": False},
        )
        legacy_checkpoint = {
            "ppo_hyperparameters": hyperparameters,
            "normalize_observations": False,
            "actor": legacy_actor.state_dict(),
        }
        restored_legacy_actor = load_actor_from_checkpoint(legacy_checkpoint, env)

        self.assertEqual(type(restored_actor).__name__, "AutoencoderActor")
        self.assertEqual(restored_actor.backbone.latent_dim, 5)
        self.assertEqual(restored_actor.classifier_width, 7)
        torch.testing.assert_close(
            restored_actor(torch.zeros(env.observation_space.shape[0])),
            actor(torch.zeros(env.observation_space.shape[0])),
        )
        self.assertEqual(type(restored_legacy_actor).__name__, "FlexibleActor")

    def test_normalizer_statistics_change_outputs_and_are_saved(self):
        """Store the statistics as buffers and apply them in the forward pass."""
        torch.manual_seed(0)
        actor = FlexibleActor(
            2,
            MLPActorBackbone(4, [8], torch.nn.ReLU, normalize_observations=True),
        )
        critics = UnifiedCritics(4, [8], torch.nn.ReLU, normalize_observations=True)
        state = torch.ones(4)
        before = actor(state).detach().clone()
        updated = set_observation_statistics(
            [actor, critics], torch.ones(4), torch.full((4,), 2.0)
        )
        self.assertEqual(updated, 2)
        self.assertFalse(torch.allclose(before, actor(state)))
        self.assertIn("backbone.observation_normalizer.mean", actor.state_dict())
        self.assertIn("observation_normalizer.std", critics.state_dict())

    def test_behavior_cloning_learns_expert_labels(self):
        """Improve the agreement with the expert above chance on a tiny set."""
        torch.manual_seed(0)
        env = plant_env(duration=0.02)
        expert = ClassicalMMCController.from_env(env)
        reference = SineReference(80.0, phase=0.4)
        observations, labels, metrics = collect_dataset(
            env,
            expert,
            reference,
            num_episodes=2,
            random_generator=np.random.default_rng(0),
        )
        self.assertEqual(observations.shape, (800, 46))
        self.assertEqual(labels.shape, (800, 20))
        self.assertEqual(len(metrics), 2)
        actor = FlexibleActor(
            20,
            MLPActorBackbone(46, [64, 64], torch.nn.ReLU, normalize_observations=True),
        )
        set_observation_statistics(
            [actor], observations.mean(axis=0), observations.std(axis=0)
        )
        initial = behavior_cloning_accuracy(actor, observations, labels)
        result = train_behavior_cloning(
            actor,
            observations,
            labels,
            epochs=15,
            batch_size=128,
            learning_rate=3e-3,
            validation_fraction=0.0,
            random_generator=np.random.default_rng(1),
            log_function=None,
        )
        self.assertGreater(result["submodule_accuracy"], initial["submodule_accuracy"])
        self.assertGreater(result["submodule_accuracy"], 0.6)
        action = greedy_action(actor, observations[0])
        self.assertEqual(action.shape, (20,))
        self.assertTrue(np.all(np.isin(action, (0, 1, 2))))

    def test_autoencoder_behavior_cloning_optimizes_reconstruction_and_actions(self):
        """Use both reconstruction and expert labels in autoencoder pretraining."""
        torch.manual_seed(4)
        observations = np.random.default_rng(4).normal(size=(32, 6)).astype(
            np.float32
        )
        labels = np.random.default_rng(5).integers(0, 3, size=(32, 2))
        actor = AutoencoderActor(
            num_submodules=2,
            backbone=AutoencoderActorBackbone(
                input_dim=6,
                hidden_dims=[8],
                latent_dim=3,
                activation_fn=torch.nn.ReLU,
                normalize_observations=True,
            ),
            classifier_depth=1,
            classifier_width=4,
            activation_fn=torch.nn.ReLU,
        )
        set_observation_statistics(
            [actor], observations.mean(axis=0), observations.std(axis=0)
        )
        decoder_weights_before = actor.backbone.decoder[0].weight.detach().clone()

        metrics = train_behavior_cloning(
            actor,
            observations,
            labels,
            epochs=2,
            batch_size=8,
            learning_rate=1e-3,
            validation_fraction=0.0,
            random_generator=np.random.default_rng(6),
            log_function=None,
        )

        self.assertTrue(np.isfinite(metrics["classification_loss"]))
        self.assertTrue(np.isfinite(metrics["reconstruction_loss"]))
        self.assertFalse(
            torch.equal(
                decoder_weights_before, actor.backbone.decoder[0].weight.detach()
            )
        )
        self.assertAlmostEqual(
            metrics["training_loss"],
            metrics["classification_loss"] + metrics["reconstruction_loss"],
            places=5,
        )


class TrainerExtensionTests(unittest.TestCase):
    """Verify critic warm-up, cost advantages, quadrature, and callbacks."""

    def test_critic_warmup_updates_only_the_critics(self):
        """Leave the actor untouched while the critics are warming up."""
        torch.manual_seed(0)
        env = plant_env(duration=4 * 50e-6)
        trainer = PPOEALTrainer(
            env=env,
            hyperparameters=test_hyperparameters(
                rollout_steps=4,
                ppo_epochs=2,
                minibatch_size=2,
                critic_warmup_iterations=1,
            ),
            enabled_costs=(True, True),
            current_reference=SineReference(50.0),
        )
        actor_before = [value.clone() for value in trainer.actor.state_dict().values()]
        critics_before = [
            value.clone() for value in trainer.critics.state_dict().values()
        ]
        metrics = trainer.train_iteration(
            rollout_log_interval=0, minibatch_log_interval=0
        )
        self.assertTrue(metrics["critic_warmup"])
        self.assertEqual(metrics["actor_updates"], 0)
        self.assertEqual(metrics["critic_updates"], 4)
        for before, after in zip(actor_before, trainer.actor.state_dict().values()):
            self.assertTrue(torch.equal(before, after))
        self.assertTrue(
            any(
                not torch.equal(before, after)
                for before, after in zip(
                    critics_before, trainer.critics.state_dict().values()
                )
            )
        )

    def test_autoencoder_actor_runs_a_ppo_update(self):
        """Update the latent classifier with PPO while not using the decoder."""
        env = plant_env(duration=2 * 50e-6)
        actor = AutoencoderActor(
            num_submodules=env.action_space.nvec.size,
            backbone=AutoencoderActorBackbone(
                input_dim=env.observation_space.shape[0],
                hidden_dims=[8],
                latent_dim=4,
                activation_fn=torch.nn.ReLU,
            ),
            classifier_depth=1,
            classifier_width=8,
            activation_fn=torch.nn.ReLU,
        )
        trainer = PPOEALTrainer(
            env=env,
            hyperparameters=test_hyperparameters(
                rollout_steps=2, ppo_epochs=1, minibatch_size=2
            ),
            enabled_costs=(True, True),
            actor=actor,
            current_reference=SineReference(40.0),
        )

        metrics = trainer.train_iteration(
            rollout_log_interval=0, minibatch_log_interval=0
        )

        self.assertGreater(metrics["actor_updates"], 0)
        self.assertEqual(
            tuple(actor(env.observation_space.sample()).shape), (1, 20, 3)
        )
        self.assertIsNone(actor.backbone.decoder[0].weight.grad)
        second = trainer.train_iteration(
            rollout_log_interval=0, minibatch_log_interval=0
        )
        self.assertFalse(second["critic_warmup"])
        self.assertGreater(second["actor_updates"], 0)

    def test_cost_advantages_are_zero_without_violation(self):
        """Zero a cost column whose rollout costs are all zero."""
        env = plant_env(duration=4 * 50e-6)
        trainer = PPOEALTrainer(
            env=env,
            hyperparameters=test_hyperparameters(
                rollout_steps=4,
                zero_cost_advantages_without_violation=True,
            ),
            enabled_costs=(True, True),
        )
        trainer.buffer.reset()
        for index in range(4):
            trainer.buffer.add(
                np.zeros(46, dtype=np.float32),
                np.ones(20, dtype=np.int64),
                0.0,
                -0.1 * index,
                np.array([0.0, 0.2 * index], dtype=np.float32),
                np.array([0.0, 0.1 * index, 0.0], dtype=np.float32),
                False,
            )
        advantages = torch.tensor(
            [[1.0, 0.1, 0.2], [2.0, -0.3, 0.4], [3.0, 0.2, -0.1], [4.0, 0.0, 0.3]]
        )
        normalized = trainer._normalized_advantages(advantages)
        torch.testing.assert_close(normalized[:, 1], torch.zeros(4))
        self.assertGreater(float(normalized[:, 2].abs().sum()), 0.0)
        self.assertAlmostEqual(float(normalized[:, 0].mean()), 0.0, places=6)

    def test_trainer_sends_reference_quadrature_to_the_environment(self):
        """Install the quadrature at reset so the observation contains it."""
        env = plant_env(duration=4 * 50e-6)
        trainer = PPOEALTrainer(
            env=env,
            hyperparameters=test_hyperparameters(rollout_steps=2),
            enabled_costs=(True, True),
            current_reference=SineReference(60.0, phase=0.5),
        )
        observation, _ = trainer._reset_environment()
        self.assertAlmostEqual(observation[1], 0.6 * math.sin(0.5), places=5)
        self.assertAlmostEqual(observation[2], 0.6 * math.cos(0.5), places=5)

    def test_iteration_callback_receives_every_iteration(self):
        """Call the callback once per PPO iteration with the metrics."""
        env = plant_env(duration=2 * 50e-6)
        trainer = PPOEALTrainer(
            env=env,
            hyperparameters=test_hyperparameters(rollout_steps=2),
            enabled_costs=(True, True),
            current_reference=SineReference(40.0),
        )
        calls = []
        trainer.train(
            episodes=2,
            checkpoint_dir=None,
            checkpoint_interval=1,
            log_interval=0,
            rollout_log_interval=0,
            minibatch_log_interval=0,
            iteration_callback=lambda iteration, metrics, active: calls.append(
                (iteration, "rollout_reward" in metrics, active is trainer)
            ),
        )
        self.assertEqual(calls, [(1, True, True), (2, True, True)])


def evaluation_case(rms, cost_1=0.0, cost_2=0.0, deviation=0.015):
    """Return a synthetic ``evaluate_policy`` result.

    Args:
        rms: Steady-state RMS tracking error in amperes.
        cost_1: Mean ripple cost.
        cost_2: Mean circulating-current cost.
        deviation: Largest relative capacitor deviation.

    Returns:
        Dictionary with the keys used by ``summarize_evaluation``.
    """
    return {
        "steady_rms_tracking_error": rms,
        "max_voltage_deviation": deviation,
        "mean_cost_1": cost_1,
        "mean_cost_2": cost_2,
    }


class TrainingDurationAndSelectionTests(unittest.TestCase):
    """Verify the time budget of the trainer and the actor selection rule."""

    def small_trainer(self):
        """Return a trainer with a two-step rollout.

        Returns:
            ``PPOEALTrainer`` instance.
        """
        return PPOEALTrainer(
            env=plant_env(duration=2 * 50e-6),
            hyperparameters=test_hyperparameters(rollout_steps=2),
            enabled_costs=(True, True),
            current_reference=SineReference(40.0),
        )

    def test_time_budget_stops_after_the_first_late_iteration(self):
        """Stop as soon as an iteration ends past the time budget."""
        trainer = self.small_trainer()
        output = StringIO()
        with redirect_stdout(output):
            history = trainer.train(
                episodes=5,
                checkpoint_dir=None,
                checkpoint_interval=1,
                log_interval=0,
                rollout_log_interval=0,
                minibatch_log_interval=0,
                time_budget_seconds=0.0,
            )
        self.assertEqual(len(history), 1)
        self.assertIn(
            "Tempo do PPO-EAL esgotado após 1 iterações", output.getvalue()
        )

    def test_early_stopping_checks_metrics_only_at_log_intervals(self):
        """Stop on a logged iteration when reward and costs meet limits."""
        trainer = self.small_trainer()
        metrics = {
            "rollout_reward": 0.0,
            "mean_cost_1": 0.0,
            "mean_cost_2": 0.0,
            "lambda_1": 0.0,
            "lambda_2": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "kl_early_stopped": False,
            "critic_warmup": False,
        }
        callback_iterations = []
        with (
            redirect_stdout(StringIO()),
            patch.object(trainer, "train_iteration", return_value=metrics),
        ):
            history = trainer.train(
                episodes=5,
                checkpoint_dir=None,
                checkpoint_interval=1,
                log_interval=2,
                rollout_log_interval=0,
                minibatch_log_interval=0,
                early_stopping_reward_threshold=-2e-4,
                early_stopping_cost_threshold=1e-4,
                iteration_callback=lambda iteration, current_metrics, active: (
                    callback_iterations.append(iteration)
                ),
            )

        self.assertEqual(len(history), 2)
        self.assertEqual(callback_iterations, [1, 2])

    def test_negative_time_budget_is_rejected(self):
        """Reject a negative time budget before training."""
        trainer = self.small_trainer()
        with self.assertRaises(ValueError):
            trainer.train(
                episodes=1,
                checkpoint_dir=None,
                checkpoint_interval=1,
                log_interval=0,
                rollout_log_interval=0,
                minibatch_log_interval=0,
                time_budget_seconds=-1.0,
            )

    def test_duration_format(self):
        """Format seconds as hours and minutes."""
        self.assertEqual(format_duration(3725.0), "1h02min")
        self.assertEqual(format_duration(-5.0), "0h00min")

    def test_selection_requires_recovery_costs_within_limits(self):
        """Reject actors that recover worse than the limits allow."""
        tolerance_2 = PPO_HYPERPARAMETERS["cost_tolerances"][1]
        baseline = (0.06, 0.002)
        ripple_limit = (1.0 + EVALUATION_RECOVERY_C1_MARGIN) * baseline[0]
        nominal = [evaluation_case(0.5), evaluation_case(0.6)]

        good = summarize_evaluation(
            nominal,
            [
                evaluation_case(0.5, 0.99 * ripple_limit),
                evaluation_case(0.5, baseline[0], 0.5 * tolerance_2),
            ],
            baseline,
        )
        circulating = summarize_evaluation(
            nominal,
            [
                evaluation_case(0.5, baseline[0], 3.0 * tolerance_2),
                evaluation_case(0.5, baseline[0]),
            ],
            baseline,
        )
        slow = summarize_evaluation(
            nominal,
            [
                evaluation_case(0.5, 1.1 * ripple_limit),
                evaluation_case(0.5, 1.1 * ripple_limit),
            ],
            baseline,
        )
        nominal_only = summarize_evaluation(nominal, [], baseline)

        self.assertTrue(good["feasible"])
        self.assertAlmostEqual(good["score"][1], 0.525)
        self.assertFalse(circulating["feasible"])
        self.assertFalse(slow["feasible"])
        self.assertLess(good["score"], slow["score"])
        self.assertTrue(nominal_only["feasible"])
        self.assertAlmostEqual(nominal_only["rms_tracking_error"], 0.55)


if __name__ == "__main__":
    unittest.main()