"""Unit tests for PPO-EAL networks and MMC rollout handling."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from MMCEnv import MMCEnv, solver as mmc_solver
from ppo_eal_networks import (
    AutoencoderActor,
    AutoencoderActorBackbone,
    FlexibleActor,
    MLPActorBackbone,
    MultiObjectiveRolloutBuffer,
    UnifiedCritics,
    set_observation_statistics,
)


class PPOEALNetworkTests(unittest.TestCase):
    """Verify network dimensions and multi-objective rollout calculations."""

    def test_autoencoder_actor_reconstructs_and_returns_mmc_policy_logits(self):
        """Keep the classifier API compatible with MMC and expose reconstructions."""
        actor = AutoencoderActor(
            num_submodules=3,
            backbone=AutoencoderActorBackbone(
                input_dim=6,
                hidden_dims=[8, 8],
                latent_dim=4,
                activation_fn=torch.nn.ReLU,
                normalize_observations=True,
            ),
            classifier_depth=1,
            classifier_width=5,
            activation_fn=torch.nn.ReLU,
        )
        set_observation_statistics(
            [actor], np.arange(6, dtype=np.float32), np.full(6, 2.0)
        )
        observations = torch.randn(2, 6)

        logits = actor(observations)
        reconstruction_logits, reconstruction, target = (
            actor.forward_with_reconstruction(observations)
        )
        action, log_probability, entropy = actor.get_action_and_value(
            observations[0]
        )

        self.assertEqual(tuple(logits.shape), (2, 3, 3))
        self.assertEqual(tuple(reconstruction_logits.shape), (2, 3, 3))
        self.assertEqual(tuple(reconstruction.shape), (2, 6))
        self.assertEqual(tuple(target.shape), (2, 6))
        self.assertEqual(tuple(action.shape), (3,))
        self.assertTrue(torch.isfinite(log_probability))
        self.assertTrue(torch.isfinite(entropy))

    def test_actor_actions_match_mmc_environment(self):
        """Ensure sampled actor actions have the shape and values MMCEnv needs."""
        environment = MMCEnv()
        observation, _ = environment.reset(seed=7)
        actor = FlexibleActor(
            environment.num_cells,
            MLPActorBackbone(
                environment.observation_space.shape[0],
                hidden_dims=[32, 16],
                activation_fn=torch.nn.ReLU,
            ),
        )

        logits = actor(observation)
        action, log_prob, entropy = actor.get_action_and_value(observation)

        self.assertEqual(tuple(logits.shape), (1, environment.num_cells, 3))
        self.assertEqual(tuple(action.shape), (environment.num_cells,))
        self.assertTrue(environment.action_space.contains(action.numpy()))
        self.assertTrue(torch.isfinite(log_prob))
        self.assertTrue(torch.isfinite(entropy))

        with (
            patch.object(
                mmc_solver, "step_simulation", wraps=mmc_solver.step_simulation
            ) as integrate,
            patch.object(mmc_solver, "y_out", wraps=mmc_solver.y_out) as sample,
        ):
            next_observation, reward, terminated, _, info = environment.step(
                action.numpy()
            )
        self.assertEqual(next_observation.shape, observation.shape)
        self.assertTrue(np.isfinite(reward))
        self.assertFalse(terminated)
        self.assertEqual(info["costs"].shape, (2,))
        self.assertEqual(integrate.call_count, environment.control_substeps)
        self.assertTrue(
            np.array_equal(
                integrate.call_args_list[0].args[0], action.numpy() - 1
            )
        )
        self.assertTrue(
            all(call.args[0] is None for call in integrate.call_args_list[1:])
        )
        self.assertEqual(sample.call_count, 1)
        self.assertAlmostEqual(info["time"], environment.control_interval)

    def test_critics_return_three_independent_batch_values(self):
        """Check the reward and two cost critics accept MMC observations."""
        critics = UnifiedCritics(
            12, hidden_dims=[16, 8], activation_fn=torch.nn.ReLU
        )
        observations = torch.zeros((4, 12))

        values = critics(observations)

        self.assertEqual(len(values), 3)
        self.assertTrue(all(tuple(value.shape) == (4,) for value in values))
        self.assertIsNot(
            critics.value_reward.network[0].weight,
            critics.value_ripple_cost.network[0].weight,
        )

    def test_gae_respects_episode_boundaries_and_bootstraps(self):
        """Check current-step done masking and final-state bootstrapping."""
        buffer = MultiObjectiveRolloutBuffer(
            buffer_size=2,
            state_dim=2,
            num_submodules=1,
            gamma=0.9,
            gae_lambda=0.8,
        )
        buffer.add([0, 0], [1], 0.0, 1.0, [0.0, 1.0], [0.0, 0.0, 0.0], True)
        buffer.add([1, 1], [2], 0.0, 1.0, [1.0, 0.0], [0.0, 0.0, 0.0], False)

        rollout = buffer.compute_gae(
            last_values=[2.0, 3.0, 4.0], last_done=False
        )

        np.testing.assert_allclose(
            rollout["advantages"].numpy(),
            [[1.0, 0.0, 1.0], [2.8, 3.7, 3.6]],
            rtol=1e-6,
        )
        self.assertEqual(tuple(rollout["returns"].shape), (2, 3))
        minibatches = list(
            MultiObjectiveRolloutBuffer.iter_minibatches(
                rollout, batch_size=1, shuffle=False
            )
        )
        self.assertEqual(
            [batch["states"].shape[0] for batch in minibatches], [1, 1]
        )

    def test_gae_bootstraps_truncated_episode_without_crossing_boundary(self):
        """Bootstrap a time-limit truncation but stop GAE recurrence."""
        buffer = MultiObjectiveRolloutBuffer(
            buffer_size=1,
            state_dim=2,
            num_submodules=1,
            gamma=0.9,
            gae_lambda=0.8,
        )
        buffer.add(
            [0, 0],
            [1],
            0.0,
            1.0,
            [0.0, 0.0],
            [0.0, 0.0, 0.0],
            True,
            next_values=[2.0, 3.0, 4.0],
            terminated=False,
        )

        rollout = buffer.compute_gae(
            last_values=[100.0, 100.0, 100.0], last_done=True
        )

        np.testing.assert_allclose(
            rollout["advantages"].numpy(), [[2.8, 2.7, 3.6]], rtol=1e-6
        )

    def test_advantage_normalization_is_per_objective(self):
        """Normalize each objective independently over the supplied batch."""
        advantages = torch.tensor([[1.0, 2.0, 4.0], [3.0, 6.0, 8.0]])

        normalized = MultiObjectiveRolloutBuffer.normalize_advantages(
            advantages, epsilon=1e-8
        )

        torch.testing.assert_close(
            normalized.mean(dim=0), torch.zeros(3), atol=1e-6, rtol=0
        )


if __name__ == "__main__":
    unittest.main()