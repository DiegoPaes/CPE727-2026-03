"""Tests for PPO-EAL optimization and MMC training integration."""

from pathlib import Path
import math
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from MMCEnv import MMCEnv
from ppo_eal_training import (
    LagrangianMultiplierManager,
    PPOEALLoss,
    PPOEALTrainer,
)


class PPOEALTrainingTests(unittest.TestCase):
    """Verify dual ascent and a complete small training iteration."""

    def test_lagrange_update_uses_violation_and_cost_change(self):
        """Apply the projected update with the specified derivative term."""
        manager = LagrangianMultiplierManager(
            init_val=1.0,
            lr=0.5,
            kd=0.2,
            tolerances=[0.1, 0.2],
        )

        updated = manager.update([0.3, 0.1])

        self.assertAlmostEqual(updated[0], 1.13, places=6)
        self.assertAlmostEqual(updated[1], 0.96, places=6)

    def test_disabled_cost_is_excluded_from_dual_and_actor_updates(self):
        """Keep disabled costs out of the dual and exact-penalty objectives."""
        manager = LagrangianMultiplierManager(
            init_val=1.0, lr=0.5, enabled_costs=(False, True)
        )
        updated = manager.update([1.0, 0.3])

        self.assertEqual(updated[0], 0.0)
        self.assertGreater(updated[1], 1.0)

        loss_function = PPOEALLoss(
            beta=1.0, enabled_costs=(False, True)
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
            rollout_steps=1,
            ppo_epochs=1,
            minibatch_size=1,
            current_reference=[100.0, -50.0, -50.0],
        )

        fixed_reference = fixed_trainer._reference_at(0.001)

        self.assertTrue((fixed_reference == [100.0, -50.0, -50.0]).all())

        sinusoidal_trainer = PPOEALTrainer(
            env=environment,
            rollout_steps=1,
            ppo_epochs=1,
            minibatch_size=1,
            current_reference=lambda time: [
                100.0 * math.sin(time),
                100.0 * math.sin(time - 2.09439510239),
                100.0 * math.sin(time + 2.09439510239),
            ],
        )

        time_reference = sinusoidal_trainer._reference_at(0.25)

        self.assertEqual(time_reference.shape, (3,))

    def test_training_iteration_updates_actor_and_critics(self):
        """Run rollout collection and PPO-EAL updates against MMCEnv."""
        environment = MMCEnv(control_substeps=1, episode_duration=3e-6)
        trainer = PPOEALTrainer(
            env=environment,
            rollout_steps=2,
            ppo_epochs=1,
            minibatch_size=2,
        )

        metrics = trainer.train_iteration()

        self.assertEqual(trainer.buffer.position, 2)
        self.assertTrue(all(value == value for value in metrics.values()))
        self.assertGreaterEqual(metrics["lambda_1"], 0.0)
        self.assertGreaterEqual(metrics["lambda_2"], 0.0)


if __name__ == "__main__":
    unittest.main()