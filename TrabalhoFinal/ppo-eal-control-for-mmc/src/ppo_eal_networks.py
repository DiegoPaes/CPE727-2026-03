"""Neural networks and rollout utilities for PPO-EAL MMC control."""

from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def _build_mlp(input_dim, hidden_dims, activation_fn, output_dim=None):
    """Build a configurable feed-forward network.

    Args:
        input_dim: Number of input features.
        hidden_dims: Width of each hidden layer.
        activation_fn: Zero-argument activation module constructor.
        output_dim: Optional number of output features for a final linear layer.

    Returns:
        A sequential network ending in a linear output layer.
    """
    if input_dim <= 0 or (output_dim is not None and output_dim <= 0):
        raise ValueError("input_dim and output_dim must be positive")
    if any(not isinstance(width, int) or width <= 0 for width in hidden_dims):
        raise ValueError("hidden_dims must contain positive integers")

    layers = []
    current_dim = input_dim
    for width in hidden_dims:
        layers.extend((nn.Linear(current_dim, width), activation_fn()))
        current_dim = width
    if output_dim is not None:
        layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)


class ObservationNormalizer(nn.Module):
    """Standardize observations with fixed per-feature statistics.

    The statistics are stored as buffers, so they are saved in the
    ``state_dict`` of the network that owns the normalizer and are not
    changed by the optimizers.
    """

    def __init__(self, input_dim):
        """Create an identity normalizer for ``input_dim`` features.

        Args:
            input_dim: Number of observation features.
        """
        super().__init__()
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError("input_dim must be a positive integer")
        self.register_buffer("mean", torch.zeros(input_dim))
        self.register_buffer("std", torch.ones(input_dim))

    def set_statistics(self, mean, std, min_std=1e-3):
        """Install the feature means and standard deviations.

        Args:
            mean: Per-feature mean, shaped (input_dim,).
            std: Per-feature standard deviation, shaped (input_dim,).
            min_std: Lower bound applied to the standard deviations.
        """
        mean = torch.as_tensor(mean, dtype=torch.float32).reshape(-1)
        std = torch.as_tensor(std, dtype=torch.float32).reshape(-1)
        if mean.shape != self.mean.shape or std.shape != self.std.shape:
            raise ValueError("statistics must match the observation size")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("statistics must be finite")
        self.mean.copy_(mean.to(self.mean.device))
        self.std.copy_(torch.clamp(std, min=float(min_std)).to(self.std.device))

    def forward(self, state):
        """Return standardized observations.

        Args:
            state: Observation tensor whose last dimension is ``input_dim``.

        Returns:
            Tensor ``(state - mean) / std`` with the same shape.
        """
        return (state - self.mean) / self.std


def set_observation_statistics(modules, mean, std, min_std=1e-3):
    """Install normalization statistics in every module that has a normalizer.

    Args:
        modules: Iterable of modules (actors, backbones, or critics).
        mean: Per-feature mean of the observations.
        std: Per-feature standard deviation of the observations.
        min_std: Lower bound applied to the standard deviations.

    Returns:
        Number of normalizers updated.
    """
    updated = 0
    for module in modules:
        for child in module.modules():
            if isinstance(child, ObservationNormalizer):
                child.set_statistics(mean, std, min_std=min_std)
                updated += 1
    return updated


class BaseActorBackbone(nn.Module, ABC):
    """Abstract feature extractor interface for actor networks."""

    def __init__(self, input_dim, latent_dim):
        """Initialize the input and latent feature dimensions."""
        super().__init__()
        if input_dim <= 0 or latent_dim <= 0:
            raise ValueError("input_dim and latent_dim must be positive")
        self.input_dim = input_dim
        self.latent_dim = latent_dim

    @abstractmethod
    def forward(self, state):
        """Transform a batch of observations into latent features."""
        raise NotImplementedError


class MLPActorBackbone(BaseActorBackbone):
    """Fully connected actor feature extractor with configurable depth."""

    def __init__(
        self, input_dim, hidden_dims, activation_fn, normalize_observations=False
    ):
        """Create an MLP backbone.

        Args:
            input_dim: Number of observation features.
            hidden_dims: Width of each hidden layer. An empty sequence uses the
                observation directly as the latent representation.
            activation_fn: Zero-argument activation module constructor.
            normalize_observations: Whether to standardize the observations
                with an ``ObservationNormalizer`` before the first layer.
        """
        if any(not isinstance(width, int) or width <= 0 for width in hidden_dims):
            raise ValueError("hidden_dims must contain positive integers")
        latent_dim = hidden_dims[-1] if hidden_dims else input_dim
        super().__init__(input_dim, latent_dim)
        self.observation_normalizer = (
            ObservationNormalizer(input_dim) if normalize_observations else None
        )
        self.network = (
            _build_mlp(input_dim, hidden_dims, activation_fn)
            if hidden_dims
            else nn.Identity()
        )

    def forward(self, state):
        """Return latent features for a batch of observations.

        Args:
            state: Observation tensor shaped (batch, input_dim).

        Returns:
            Latent feature tensor shaped (batch, latent_dim).
        """
        if self.observation_normalizer is not None:
            state = self.observation_normalizer(state)
        return self.network(state)


class AutoencoderActorBackbone(BaseActorBackbone):
    """Encode observations into a latent space and reconstruct them."""

    def __init__(
        self,
        input_dim,
        hidden_dims,
        latent_dim,
        activation_fn,
        normalize_observations=False,
    ):
        """Build symmetric encoder and decoder MLPs.

        Args:
            input_dim: Number of observation features.
            hidden_dims: Encoder and decoder hidden widths, in order from the
                observation toward the latent representation.
            latent_dim: Number of features in the bottleneck representation.
            activation_fn: Zero-argument activation module constructor.
            normalize_observations: Whether to standardize observations before
                encoding and use standardized observations as reconstruction
                targets.
        """
        if not isinstance(latent_dim, int) or latent_dim <= 0:
            raise ValueError("latent_dim must be a positive integer")
        if any(not isinstance(width, int) or width <= 0 for width in hidden_dims):
            raise ValueError("hidden_dims must contain positive integers")
        super().__init__(input_dim, latent_dim)
        self.observation_normalizer = (
            ObservationNormalizer(input_dim) if normalize_observations else None
        )
        self.encoder = _build_mlp(
            input_dim, hidden_dims, activation_fn, output_dim=latent_dim
        )
        self.decoder = _build_mlp(
            latent_dim,
            list(reversed(hidden_dims)),
            activation_fn,
            output_dim=input_dim,
        )

    def forward(self, state):
        """Encode a batch of observations into latent features.

        Args:
            state: Batch of raw observations shaped ``(batch, input_dim)``.

        Returns:
            Latent features shaped ``(batch, latent_dim)``.
        """
        if self.observation_normalizer is not None:
            state = self.observation_normalizer(state)
        return self.encoder(state)

    def reconstruct(self, latent):
        """Decode latent features into standardized observation estimates.

        Args:
            latent: Tensor shaped ``(batch, latent_dim)``.

        Returns:
            Reconstructed observations in normalized feature space when an
            observation normalizer is enabled, or in raw input space otherwise.
        """
        return self.decoder(latent)

    def reconstruction_target(self, state):
        """Return the observation target in the decoder's output space.

        Args:
            state: Batch of raw observations.

        Returns:
            Raw or standardized observations matching the decoder output.
        """
        if self.observation_normalizer is not None:
            return self.observation_normalizer(state)
        return state


class FlexibleActor(nn.Module):
    """Factorized categorical policy with an interchangeable backbone."""

    def __init__(self, num_submodules, backbone):
        """Create the policy head for the MMC submodule action space.

        Args:
            num_submodules: Number of independently controlled submodules.
            backbone: Feature extractor implementing BaseActorBackbone.
        """
        super().__init__()
        if num_submodules <= 0:
            raise ValueError("num_submodules must be positive")
        if not isinstance(backbone, BaseActorBackbone):
            raise TypeError("backbone must inherit from BaseActorBackbone")
        self.num_submodules = num_submodules
        self.backbone = backbone
        self.action_head = nn.Linear(backbone.latent_dim, num_submodules * 3)

    def forward(self, state):
        """Return logits shaped as (batch, submodules, 3).

        A single observation is treated as a batch of size one.
        """
        state = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=next(self.action_head.parameters()).device,
        )
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if state.ndim != 2 or state.shape[-1] != self.backbone.input_dim:
            raise ValueError(
                f"state must have shape (batch, {self.backbone.input_dim})"
            )
        features = self.backbone(state)
        logits = self.action_head(features)
        return logits.reshape(-1, self.num_submodules, 3)

    def get_action_and_value(self, state, action=None):
        """Sample or score actions and return joint log-probability/entropy.

        Args:
            state: One observation or a batch of observations.
            action: Optional action indices to score, shaped like the sampled
                action. Each submodule action is in {0, 1, 2}.

        Returns:
            Action indices, summed log-probabilities, and summed entropies.
            For a single observation, the batch dimension is removed.
        """
        single_state = torch.as_tensor(state).ndim == 1
        logits = self.forward(state)
        distribution = Categorical(logits=logits)

        if action is None:
            action = distribution.sample()
        else:
            action = torch.as_tensor(
                action, dtype=torch.int64, device=logits.device
            )
            if single_state and action.ndim == 1:
                action = action.unsqueeze(0)

        log_prob = distribution.log_prob(action).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        if single_state:
            return action.squeeze(0), log_prob.squeeze(0), entropy.squeeze(0)
        return action, log_prob, entropy


class AutoencoderActor(FlexibleActor):
    """Factorized categorical policy with an autoencoder feature extractor."""

    def __init__(
        self,
        num_submodules,
        backbone,
        classifier_depth,
        classifier_width,
        activation_fn,
    ):
        """Create a policy with a shallow classifier over latent features.

        Args:
            num_submodules: Number of independently controlled submodules.
            backbone: ``AutoencoderActorBackbone`` instance.
            classifier_depth: Number of hidden layers in the classifier; zero
                creates a linear classifier.
            classifier_width: Width of each classifier hidden layer.
            activation_fn: Zero-argument activation module constructor.
        """
        if not isinstance(backbone, AutoencoderActorBackbone):
            raise TypeError("backbone must be an AutoencoderActorBackbone")
        if not isinstance(num_submodules, int) or num_submodules <= 0:
            raise ValueError("num_submodules must be a positive integer")
        if not isinstance(classifier_depth, int) or classifier_depth < 0:
            raise ValueError("classifier_depth must be a non-negative integer")
        if not isinstance(classifier_width, int) or classifier_width <= 0:
            raise ValueError("classifier_width must be a positive integer")

        nn.Module.__init__(self)
        self.num_submodules = num_submodules
        self.backbone = backbone
        self.classifier_depth = classifier_depth
        self.classifier_width = classifier_width
        self.action_head = _build_mlp(
            backbone.latent_dim,
            [classifier_width] * classifier_depth,
            activation_fn,
            output_dim=num_submodules * 3,
        )

    def forward_with_reconstruction(self, state):
        """Return policy logits and the autoencoder reconstruction pair.

        Args:
            state: One observation or a batch shaped ``(batch, input_dim)``.

        Returns:
            Tuple of logits shaped ``(batch, submodules, 3)``, reconstructed
            observations, and reconstruction targets.
        """
        state = torch.as_tensor(
            state, dtype=torch.float32, device=self.action_head[0].weight.device
        )
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if state.ndim != 2 or state.shape[-1] != self.backbone.input_dim:
            raise ValueError(
                f"state must have shape (batch, {self.backbone.input_dim})"
            )
        latent = self.backbone(state)
        logits = self.action_head(latent).reshape(-1, self.num_submodules, 3)
        reconstruction = self.backbone.reconstruct(latent)
        target = self.backbone.reconstruction_target(state)
        return logits, reconstruction, target


class SingleCritic(nn.Module):
    """Scalar value estimator with a configurable MLP architecture."""

    def __init__(self, input_dim, hidden_dims, activation_fn):
        """Create a critic network.

        Args:
            input_dim: Number of observation features.
            hidden_dims: Width of each hidden layer.
            activation_fn: Zero-argument activation module constructor.
        """
        super().__init__()
        self.input_dim = input_dim
        self.network = _build_mlp(input_dim, hidden_dims, activation_fn, 1)

    def forward(self, state):
        """Estimate values for one observation or a batch."""
        state = torch.as_tensor(
            state, dtype=torch.float32, device=next(self.parameters()).device
        )
        single_state = state.ndim == 1
        if single_state:
            state = state.unsqueeze(0)
        if state.ndim != 2 or state.shape[-1] != self.input_dim:
            raise ValueError(f"state must have shape (batch, {self.input_dim})")
        values = self.network(state).squeeze(-1)
        return values.squeeze(0) if single_state else values


class UnifiedCritics(nn.Module):
    """Three independent critics sharing an identical network architecture."""

    def __init__(
        self, input_dim, hidden_dims, activation_fn, normalize_observations=False
    ):
        """Create reward, voltage-ripple, and circulating-current critics.

        Args:
            input_dim: Number of observation features.
            hidden_dims: Shared hidden-layer widths for all three critics.
            activation_fn: Shared activation module constructor.
            normalize_observations: Whether to standardize the observations
                with an ``ObservationNormalizer`` shared by the three critics.
        """
        super().__init__()
        self.observation_normalizer = (
            ObservationNormalizer(input_dim) if normalize_observations else None
        )
        self.value_reward = SingleCritic(input_dim, hidden_dims, activation_fn)
        self.value_ripple_cost = SingleCritic(
            input_dim, hidden_dims, activation_fn
        )
        self.value_circulating_cost = SingleCritic(
            input_dim, hidden_dims, activation_fn
        )

    def forward(self, state):
        """Return reward and both cost value estimates.

        Args:
            state: One observation shaped (obs_dim,) or a batch shaped
                (batch, obs_dim), as a tensor or an array.

        Returns:
            Tuple with the reward, ripple-cost, and circulating-cost values,
            each shaped (batch,), or scalars for a single observation.
        """
        if self.observation_normalizer is not None:
            state = torch.as_tensor(
                state,
                dtype=torch.float32,
                device=self.observation_normalizer.mean.device,
            )
            state = self.observation_normalizer(state)
        return (
            self.value_reward(state),
            self.value_ripple_cost(state),
            self.value_circulating_cost(state),
        )


def _as_numpy(value):
    """Convert a tensor or array-like value into a detached NumPy array."""
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


class MultiObjectiveRolloutBuffer:
    """Store MMC transitions and calculate reward/cost GAE targets."""

    def __init__(
        self, buffer_size, state_dim, num_submodules, gamma, gae_lambda
    ):
        """Allocate fixed-size storage for a rollout.

        Args:
            buffer_size: Maximum number of transitions in the rollout.
            state_dim: Number of observation features.
            num_submodules: Number of discrete action components.
            gamma: Discount factor.
            gae_lambda: GAE smoothing factor.
        """
        dimensions = (buffer_size, state_dim, num_submodules)
        if any(not isinstance(value, int) or value <= 0 for value in dimensions):
            raise ValueError("buffer dimensions must be positive integers")
        if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be between zero and one")
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.num_submodules = num_submodules
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.reset()

    def reset(self):
        """Clear stored transitions and make the buffer ready for collection."""
        self.states = np.zeros(
            (self.buffer_size, self.state_dim), dtype=np.float32
        )
        self.actions = np.zeros(
            (self.buffer_size, self.num_submodules), dtype=np.int64
        )
        self.log_probs = np.zeros(self.buffer_size, dtype=np.float32)
        self.rewards = np.zeros(self.buffer_size, dtype=np.float32)
        self.costs = np.zeros((self.buffer_size, 2), dtype=np.float32)
        self.values = np.zeros((self.buffer_size, 3), dtype=np.float32)
        self.dones = np.zeros(self.buffer_size, dtype=np.float32)
        self.terminateds = np.zeros(self.buffer_size, dtype=np.float32)
        self.next_values = np.zeros((self.buffer_size, 3), dtype=np.float32)
        self.has_next_values = np.zeros(self.buffer_size, dtype=bool)
        self.position = 0

    def add(
        self,
        state,
        action,
        log_prob,
        reward,
        costs,
        values,
        done,
        next_values=None,
        terminated=None,
    ):
        """Append one transition from MMCEnv and the PPO-EAL networks.

        Args:
            state: Observation returned by MMCEnv, shaped (state_dim,).
            action: Actor action indices, shaped (num_submodules,).
            log_prob: Joint log-probability returned by the actor.
            reward: Scalar reward returned by MMCEnv.
            costs: Two costs from ``info["costs"]`` in ripple/circulating
                current order.
            values: Reward, ripple-cost, and circulating-cost critic values.
            done: Whether the transition ends an episode, including truncation.
            next_values: Optional critic values for the observation after this
                transition, used to bootstrap truncated episodes.
            terminated: Whether the transition ended in a terminal state. If
                omitted, ``done`` is used for backward compatibility.
        """
        if self.position >= self.buffer_size:
            raise RuntimeError("rollout buffer is full; reset it before adding")

        state_array = _as_numpy(state)
        action_array = _as_numpy(action)
        costs_array = _as_numpy(costs)
        values_array = _as_numpy(values)
        next_values_array = (
            None if next_values is None else _as_numpy(next_values)
        )
        if state_array.shape != (self.state_dim,):
            raise ValueError(f"state must have shape ({self.state_dim},)")
        if action_array.shape != (self.num_submodules,):
            raise ValueError(
                f"action must have shape ({self.num_submodules},)"
            )
        if costs_array.shape != (2,):
            raise ValueError("costs must contain ripple and circulating costs")
        if values_array.shape != (3,):
            raise ValueError("values must contain one value per objective")
        if next_values_array is not None and next_values_array.shape != (3,):
            raise ValueError("next_values must contain one value per objective")

        index = self.position
        self.states[index] = state_array
        self.actions[index] = action_array
        self.log_probs[index] = float(_as_numpy(log_prob))
        self.rewards[index] = float(reward)
        self.costs[index] = costs_array
        self.values[index] = values_array
        self.dones[index] = float(done)
        self.terminateds[index] = float(done if terminated is None else terminated)
        if next_values_array is not None:
            self.next_values[index] = next_values_array
            self.has_next_values[index] = True
        self.position += 1

    def compute_gae(self, last_values, last_done, device="cpu"):
        """Calculate separate GAE advantages and TD targets for all objectives.

        Args:
            last_values: Three critic estimates for the observation after the
                final stored transition.
            last_done: Whether that final transition ended an episode.
            device: Torch device for the returned training tensors.

        Returns:
            Dictionary containing rollout tensors, raw advantages, and return
            targets for reward and both costs.
        """
        if self.position == 0:
            raise RuntimeError("cannot calculate GAE for an empty buffer")
        last_values = _as_numpy(last_values).astype(np.float32)
        if last_values.shape != (3,):
            raise ValueError("last_values must contain one value per objective")

        count = self.position
        rewards_and_costs = np.column_stack(
            (self.rewards[:count], self.costs[:count])
        )
        advantages = np.zeros((count, 3), dtype=np.float32)
        next_advantages = np.zeros(3, dtype=np.float32)

        for index in reversed(range(count)):
            if self.dones[index]:
                if self.terminateds[index] or not self.has_next_values[index]:
                    next_values = np.zeros(3, dtype=np.float32)
                else:
                    next_values = self.next_values[index]
                continuation = 0.0
            elif index == count - 1:
                if last_done:
                    next_values = np.zeros(3, dtype=np.float32)
                    continuation = 0.0
                else:
                    next_values = last_values
                    continuation = 1.0
            else:
                next_values = self.values[index + 1]
                continuation = 1.0

            delta = (
                rewards_and_costs[index]
                + self.gamma * next_values
                - self.values[index]
            )
            next_advantages = (
                delta
                + self.gamma
                * self.gae_lambda
                * continuation
                * next_advantages
            )
            advantages[index] = next_advantages

        returns = advantages + self.values[:count]
        rollout = {
            "states": torch.as_tensor(self.states[:count], device=device),
            "actions": torch.as_tensor(self.actions[:count], device=device),
            "log_probs": torch.as_tensor(self.log_probs[:count], device=device),
            "values": torch.as_tensor(self.values[:count], device=device),
            "advantages": torch.as_tensor(advantages, device=device),
            "returns": torch.as_tensor(returns, device=device),
        }
        for objective_index, objective in enumerate(("r", "c1", "c2")):
            rollout[f"adv_{objective}"] = rollout["advantages"][:, objective_index]
            rollout[f"ret_{objective}"] = rollout["returns"][:, objective_index]
        return rollout

    @staticmethod
    def normalize_advantages(advantages, epsilon):
        """Normalize each objective's advantages across a batch or epoch.

        Args:
            advantages: Tensor shaped (batch, 3), ordered as reward and costs.
            epsilon: Small positive value for numerical stability.

        Returns:
            Standardized advantages with the same shape as the input.
        """
        if advantages.ndim != 2 or advantages.shape[-1] != 3:
            raise ValueError("advantages must have shape (batch, 3)")
        mean = advantages.mean(dim=0, keepdim=True)
        standard_deviation = advantages.std(
            dim=0, keepdim=True, unbiased=False
        )
        return (advantages - mean) / (standard_deviation + epsilon)

    @staticmethod
    def iter_minibatches(rollout, batch_size, shuffle=True):
        """Yield mini-batches for one PPO optimization epoch.

        Call this method once per epoch to reshuffle the rollout. A final
        mini-batch smaller than batch_size is retained.

        Args:
            rollout: Tensor dictionary returned by compute_gae.
            batch_size: Maximum number of transitions in each mini-batch.
            shuffle: Whether to randomize transition order for this epoch.

        Yields:
            Dictionaries containing the same tensor fields for each batch.
        """
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        states = rollout.get("states")
        if not torch.is_tensor(states) or states.ndim == 0:
            raise ValueError("rollout must contain a batched states tensor")
        transition_count = states.shape[0]
        if transition_count == 0:
            raise ValueError("rollout must contain at least one transition")

        if shuffle:
            indices = torch.randperm(transition_count, device=states.device)
        else:
            indices = torch.arange(transition_count, device=states.device)
        for start in range(0, transition_count, batch_size):
            batch_indices = indices[start:start + batch_size]
            yield {
                name: value[batch_indices.to(value.device)]
                for name, value in rollout.items()
                if torch.is_tensor(value)
                and value.ndim > 0
                and value.shape[0] == transition_count
            }