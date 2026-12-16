"""Deep Q-Network training for Gymnasium's 4×4 FrozenLake."""

import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn, optim

from rl_utils import (
    Evaluation,
    FrozenLakeEnvironment,
    discrete_spaces,
    evaluate_policy,
    make_env,
    policy_grid,
)


@dataclass(frozen=True)
class DQNConfig:
    """Training parameters for DQN with replay and a target network.

    Attributes:
        episode_count: Number of training episodes.
        maximum_steps_per_episode: Rollout limit for one episode.
        discount_factor: Weight applied to the estimated next-state value.
        learning_rate: Adam optimizer step size.
        batch_size: Number of transitions sampled for each gradient update.
        replay_capacity: Maximum number of transitions retained in memory.
        target_update_interval: Environment steps between target-network copies.
        initial_epsilon: Initial probability of selecting a random action.
        minimum_epsilon: Lower bound for the exploration probability.
        epsilon_decay: Multiplicative exploration decay after each episode.
        hidden_layer_size: Width of each hidden fully connected layer.
    """

    episode_count: int = 5_000
    maximum_steps_per_episode: int = 100
    discount_factor: float = 0.99
    learning_rate: float = 1e-3
    batch_size: int = 64
    replay_capacity: int = 10_000
    target_update_interval: int = 100
    initial_epsilon: float = 1.0
    minimum_epsilon: float = 0.03
    epsilon_decay: float = 0.995
    hidden_layer_size: int = 64

    def __post_init__(self) -> None:
        positive_values = (
            self.episode_count,
            self.maximum_steps_per_episode,
            self.batch_size,
            self.replay_capacity,
            self.target_update_interval,
            self.hidden_layer_size,
        )
        if any(value <= 0 for value in positive_values):
            raise ValueError("Episode, step, buffer, batch, and network sizes must be positive")
        if self.batch_size > self.replay_capacity:
            raise ValueError("batch_size cannot exceed replay_capacity")
        if not 0.0 <= self.discount_factor <= 1.0:
            raise ValueError("discount_factor must be between 0 and 1")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= self.minimum_epsilon <= self.initial_epsilon <= 1.0:
            raise ValueError("Epsilon values must satisfy 0 <= minimum <= initial <= 1")
        if not 0.0 < self.epsilon_decay <= 1.0:
            raise ValueError("epsilon_decay must be in (0, 1]")


@dataclass(frozen=True)
class DQNResult:
    """Trained policy, learning curves, and final evaluation metrics.

    Attributes:
        policy: Greedy action index for every state.
        action_values: Network estimates with shape ``(state_count, action_count)``.
        episode_returns: Undiscounted return collected in each training episode.
        episode_successes: One for a goal-reaching episode and zero otherwise.
        mean_losses: Mean minibatch loss per episode; NaN when no update was run.
        final_epsilon: Exploration probability after the final training episode.
        elapsed_seconds: Training time, excluding policy evaluation.
        evaluation: Performance of the learned policy on fresh seeded episodes.
    """

    policy: NDArray[np.int64]
    action_values: NDArray[np.float32]
    episode_returns: NDArray[np.float64]
    episode_successes: NDArray[np.float64]
    mean_losses: NDArray[np.float64]
    final_epsilon: float
    elapsed_seconds: float
    evaluation: Evaluation


class QNetwork(nn.Module):
    """Map one-hot state vectors to action values for each possible action."""

    def __init__(self, state_count: int, action_count: int, hidden_size: int) -> None:
        """Build a fully connected Q function.

        Args:
            state_count: Input width, equal to the number of discrete states.
            action_count: Output width, equal to the number of discrete actions.
            hidden_size: Number of units in each hidden layer.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_count, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, state_vectors: Tensor) -> Tensor:
        """Return one action-value vector for each input state vector.

        Args:
            state_vectors: Float tensor shaped ``(batch_size, state_count)``.

        Returns:
            Float tensor shaped ``(batch_size, action_count)``.
        """
        return self.layers(state_vectors)


class ReplayBuffer:
    """Fixed-capacity NumPy replay buffer storing discrete transitions.

    Each entry stores ``(state, action, reward, next_state, terminated)``. The
    terminal flag distinguishes a true MDP terminal state from a time-limit cutoff.
    """

    def __init__(self, capacity: int) -> None:
        """Allocate storage for at most ``capacity`` transitions.

        Args:
            capacity: Positive number of transitions the buffer retains.

        Raises:
            ValueError: If ``capacity`` is not positive.
        """
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.states = np.zeros(capacity, dtype=np.int64)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros(capacity, dtype=np.int64)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self._next_index = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
    ) -> None:
        """Append a transition, replacing the oldest entry when full.

        Args:
            state: Discrete state before the action.
            action: Discrete action selected by the behavior policy.
            reward: Scalar reward received after acting.
            next_state: Discrete state observed after the action.
            terminated: Whether the environment reached an MDP terminal state.
        """
        index = self._next_index
        self.states[index] = state
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_states[index] = next_state
        self.terminated[index] = float(terminated)
        self._next_index = (index + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.float32],
        NDArray[np.int64],
        NDArray[np.float32],
    ]:
        """Sample a uniformly random minibatch without replacement.

        Args:
            batch_size: Number of transitions to return.
            rng: NumPy random generator used to select buffer positions.

        Returns:
            Arrays for states, actions, rewards, next states, and terminal flags.

        Raises:
            ValueError: If the requested batch is larger than the current buffer.
        """
        if batch_size > self._size:
            raise ValueError("Cannot sample more transitions than the buffer contains")
        indices = rng.choice(self._size, size=batch_size, replace=False)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.terminated[indices],
        )


def _state_batch(states: NDArray[np.int64], state_vectors: NDArray[np.float32]) -> Tensor:
    """Gather precomputed float32 one-hot vectors for discrete states.

    Args:
        states: Integer state indices from a replay batch.
        state_vectors: One-hot lookup table indexed by state.

    Returns:
        A two-dimensional PyTorch tensor of shape ``(batch_size, state_count)``.
    """
    return torch.from_numpy(state_vectors[states])


def train_dqn(
    environment: FrozenLakeEnvironment,
    config: DQNConfig | None = None,
    seed: int = 7,
) -> DQNResult:
    """Train a DQN using experience replay and a periodically copied target network.

    The target is ``r + gamma * max_a' Q_target(s', a')`` for nonterminal
    transitions. Time-limit truncation ends the rollout but retains this bootstrap.

    Args:
        environment: A Gymnasium environment with discrete states and actions.
        config: Network, replay, optimization, and exploration parameters. Defaults
            to ``DQNConfig`` when omitted.
        seed: Seed for Python, NumPy, PyTorch, the action space, and environment resets.

    Returns:
        The greedy policy, network action values, learning histories, runtime,
        final exploration rate, and evaluation metrics.
    """
    settings = config or DQNConfig()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    observation_space, action_space = discrete_spaces(environment)
    action_space.seed(seed)
    state_count = observation_space.n
    action_count = action_space.n
    state_vectors = np.eye(state_count, dtype=np.float32)

    online_network = QNetwork(state_count, action_count, settings.hidden_layer_size)
    target_network = QNetwork(state_count, action_count, settings.hidden_layer_size)
    target_network.load_state_dict(online_network.state_dict())
    target_network.eval()

    optimizer = optim.Adam(online_network.parameters(), lr=settings.learning_rate)
    loss_function = nn.SmoothL1Loss()
    replay_buffer = ReplayBuffer(settings.replay_capacity)
    rng = np.random.default_rng(seed)

    episode_returns = np.zeros(settings.episode_count, dtype=np.float64)
    episode_successes = np.zeros(settings.episode_count, dtype=np.float64)
    mean_losses = np.full(settings.episode_count, np.nan, dtype=np.float64)
    epsilon = settings.initial_epsilon
    environment_step_count = 0
    start_time = time.perf_counter()

    for episode_index in range(settings.episode_count):
        state, _ = environment.reset(seed=seed + episode_index)
        episode_return = 0.0
        episode_losses: list[float] = []

        for _ in range(settings.maximum_steps_per_episode):
            if random.random() < epsilon:
                action = random.randrange(action_count)
            else:
                state_tensor = torch.from_numpy(state_vectors[state]).unsqueeze(0)
                with torch.no_grad():
                    action = int(online_network(state_tensor).argmax(dim=1).item())

            next_state, reward, terminated, truncated, _ = environment.step(action)
            replay_buffer.add(state, action, float(reward), next_state, terminated)
            episode_return += float(reward)
            state = next_state
            environment_step_count += 1

            if len(replay_buffer) >= settings.batch_size:
                (states, actions, rewards, next_states, terminal_flags) = replay_buffer.sample(
                    settings.batch_size,
                    rng,
                )
                state_batch = _state_batch(states, state_vectors)
                action_batch = torch.from_numpy(actions).long().unsqueeze(1)
                reward_batch = torch.from_numpy(rewards).unsqueeze(1)
                next_state_batch = _state_batch(next_states, state_vectors)
                terminal_batch = torch.from_numpy(terminal_flags).unsqueeze(1)

                predicted_values = online_network(state_batch).gather(1, action_batch)
                with torch.no_grad():
                    next_values = target_network(next_state_batch).max(dim=1, keepdim=True).values
                    target_values = reward_batch + settings.discount_factor * next_values * (
                        1.0 - terminal_batch
                    )

                loss = loss_function(predicted_values, target_values)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(online_network.parameters(), max_norm=10.0)
                optimizer.step()
                episode_losses.append(float(loss.item()))

                if environment_step_count % settings.target_update_interval == 0:
                    target_network.load_state_dict(online_network.state_dict())

            if terminated or truncated:
                break

        episode_returns[episode_index] = episode_return
        episode_successes[episode_index] = float(episode_return > 0.0)
        if episode_losses:
            mean_losses[episode_index] = float(np.mean(episode_losses))
        epsilon = max(settings.minimum_epsilon, epsilon * settings.epsilon_decay)

    elapsed_seconds = time.perf_counter() - start_time
    with torch.no_grad():
        all_states = torch.from_numpy(state_vectors)
        action_values = online_network(all_states).cpu().numpy()
    policy = np.argmax(action_values, axis=1).astype(np.int64)
    evaluation = evaluate_policy(environment, policy, episode_count=1_000, seed=seed + 10_000)

    return DQNResult(
        policy=policy,
        action_values=action_values,
        episode_returns=episode_returns,
        episode_successes=episode_successes,
        mean_losses=mean_losses,
        final_epsilon=epsilon,
        elapsed_seconds=elapsed_seconds,
        evaluation=evaluation,
    )


def run_dqn(
    seed: int = 7,
    config: DQNConfig | None = None,
    slippery: bool = True,
) -> DQNResult:
    """Create, train, evaluate, and close a FrozenLake environment.

    Args:
        seed: Random seed shared by training and evaluation.
        config: DQN parameters; uses documented defaults when omitted.
        slippery: Whether actions can drift to a neighboring direction.

    Returns:
        The complete ``DQNResult`` for this run.
    """
    environment = make_env(seed=seed, slippery=slippery)
    try:
        return train_dqn(environment, config=config, seed=seed)
    finally:
        environment.close()


def main() -> None:
    """Print the default DQN result for command-line use."""
    result = run_dqn()
    print("DQN (PyTorch CPU)")
    print(
        f"Episodes: {len(result.episode_returns)} | Runtime: {result.elapsed_seconds:.2f} s | "
        f"Final epsilon: {result.final_epsilon:.3f}"
    )
    print(
        f"Success rate: {result.evaluation.success_rate:.3f} | "
        f"Mean return: {result.evaluation.mean_return:.3f} | "
        f"Mean steps: {result.evaluation.mean_episode_length:.2f}"
    )
    print("Policy:\n", policy_grid(result.policy))


if __name__ == "__main__":
    main()
