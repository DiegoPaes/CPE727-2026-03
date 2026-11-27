"""Tests for PPO-EAL optimization and MMC training integration."""

from pathlib import Path
import math
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from MMCEnv import MMCEnv
from ppo_eal_training import (
    LagrangianMultiplierManager,
    PPOEALLoss,
    PPOEALTrainer,
)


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
        environment = MMCEnv(num_phases=1, control_substeps=1)
        trainer = PPOEALTrainer(
            env=environment,
            hyperparameters=test_hyperparameters(),
            enabled_costs=(True, True),
        )

        with tempfile.TemporaryDirectory() as checkpoint_directory:
            trainer._save_checkpoint(checkpoint_directory, episode=1)
            checkpoint_path = (
                Path(checkpoint_directory) / "ppo_eal_iteration_0001.pt"
            )
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )

        self.assertEqual(checkpoint["num_phases"], 1)
        self.assertEqual(checkpoint["observation_dim"], 23)
        self.assertEqual(checkpoint["num_submodules"], 20)

    def test_training_iteration_updates_actor_and_critics(self):
        """Run rollout collection and PPO-EAL updates against MMCEnv."""
        environment = MMCEnv(control_substeps=1, episode_duration=3e-6)
        trainer = PPOEALTrainer(
            env=environment,
            hyperparameters=test_hyperparameters(rollout_steps=2),
            enabled_costs=(True, True),
        )

        history = trainer.train(
            episodes=1,
            checkpoint_dir=None,
            checkpoint_interval=1,
            log_interval=0,
            rollout_log_interval=0,
            minibatch_log_interval=0,
        )

        self.assertEqual(trainer.buffer.position, 2)
        self.assertEqual(len(history), 1)
        self.assertTrue(all(value == value for value in history[0].values()))
        self.assertGreaterEqual(history[0]["lambda_1"], 0.0)
        self.assertGreaterEqual(history[0]["lambda_2"], 0.0)


if __name__ == "__main__":
    unittest.main()