"""Tests for PPO-EAL optimization and MMC training integration."""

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

from MMCEnv import MMCEnv
from ppo_eal_training import (
    LagrangianMultiplierManager,
    PPOEALLoss,
    PPOEALTrainer,
)
from main import (
    PPO_HYPERPARAMETERS,
    RandomizedPhaseReference,
    create_training_env,
    enabled_costs,
    load_pretrained_networks,
    set_random_seed,
)
from ppo_eal_networks import FlexibleActor, MLPActorBackbone, UnifiedCritics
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

    def test_default_staged_training_uses_only_second_cost(self):
        """Enable J_C2 while keeping J_C1 inactive for staged training."""
        self.assertEqual(enabled_costs(), (False, True))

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


if __name__ == "__main__":
    unittest.main()