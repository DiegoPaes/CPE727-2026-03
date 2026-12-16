"""Tabular, model-free Q-Learning for Gymnasium's FrozenLake."""

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rl_utils import (
    Evaluation,
    FrozenLakeEnvironment,
    discrete_spaces,
    evaluate_policy,
    make_env,
    policy_grid,
    set_seed,
)


@dataclass(frozen=True)
class QLearningConfig:
    """Hyperparameters for tabular Q-Learning.

    Attributes:
        episode_count: Number of training episodes.
        maximum_steps_per_episode: Rollout limit for one episode.
        learning_rate: Step size used in the temporal-difference update.
        discount_factor: Weight assigned to future action values.
        initial_epsilon: Initial probability of taking a random action.
        minimum_epsilon: Lower bound for the exploration probability.
        epsilon_decay: Multiplicative exploration decay after each episode.
    """

    episode_count: int = 12_000
    maximum_steps_per_episode: int = 100
    learning_rate: float = 0.10
    discount_factor: float = 0.99
    initial_epsilon: float = 1.0
    minimum_epsilon: float = 0.03
    epsilon_decay: float = 0.9995

    def __post_init__(self) -> None:
        if self.episode_count <= 0 or self.maximum_steps_per_episode <= 0:
            raise ValueError("Episode and step counts must be positive")
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0.0 <= self.discount_factor <= 1.0:
            raise ValueError("discount_factor must be between 0 and 1")
        if not 0.0 <= self.minimum_epsilon <= self.initial_epsilon <= 1.0:
            raise ValueError("Epsilon values must satisfy 0 <= minimum <= initial <= 1")
        if not 0.0 < self.epsilon_decay <= 1.0:
            raise ValueError("epsilon_decay must be in (0, 1]")


@dataclass(frozen=True)
class QLearningResult:
    """Learned Q table, greedy policy, learning curves, and evaluation.

    Attributes:
        policy: Greedy action index for each state.
        action_values: Learned table with shape ``(state_count, action_count)``.
        episode_returns: Undiscounted return collected in each training episode.
        episode_successes: One for a goal-reaching episode and zero otherwise.
        final_epsilon: Exploration probability after the final training episode.
        elapsed_seconds: Training time, excluding policy evaluation.
        evaluation: Performance of the learned policy on fresh seeded episodes.
    """

    policy: NDArray[np.int64]
    action_values: NDArray[np.float64]
    episode_returns: NDArray[np.float64]
    episode_successes: NDArray[np.float64]
    final_epsilon: float
    elapsed_seconds: float
    evaluation: Evaluation


def train_q_learning(
    environment: FrozenLakeEnvironment,
    config: QLearningConfig | None = None,
    seed: int = 7,
) -> QLearningResult:
    """Train a tabular action-value function with epsilon-greedy exploration.

    The update is ``Q(s,a) += alpha * (r + gamma max_a' Q(s',a') - Q(s,a))``.
    A time-limit truncation ends data collection but still bootstraps from ``s'``;
    a true terminal transition does not.

    Args:
        environment: A Gymnasium environment with discrete state and action spaces.
        config: Learning, exploration, and rollout parameters. Defaults to
            ``QLearningConfig`` when omitted.
        seed: Seed for Python, NumPy, the action space, and environment resets.

    Returns:
        Learned policy and action values, episode histories, runtime, and evaluation.
    """
    settings = config or QLearningConfig()
    set_seed(seed)
    observation_space, action_space = discrete_spaces(environment)
    action_space.seed(seed)
    action_values = np.zeros((observation_space.n, action_space.n), dtype=np.float64)
    episode_returns = np.zeros(settings.episode_count, dtype=np.float64)
    episode_successes = np.zeros(settings.episode_count, dtype=np.float64)
    epsilon = settings.initial_epsilon
    start_time = time.perf_counter()

    for episode_index in range(settings.episode_count):
        state, _ = environment.reset(seed=seed + episode_index)
        episode_return = 0.0

        for _ in range(settings.maximum_steps_per_episode):
            if np.random.random() < epsilon:
                action = action_space.sample()
            else:
                action = int(np.argmax(action_values[state]))

            next_state, reward, terminated, truncated, _ = environment.step(action)
            # A time-limit truncation is not an MDP terminal state: retain its bootstrap value.
            bootstrap_value = (
                0.0
                if terminated
                else settings.discount_factor * float(np.max(action_values[next_state]))
            )
            target = float(reward) + bootstrap_value
            action_values[state, action] += settings.learning_rate * (
                target - action_values[state, action]
            )

            episode_return += float(reward)
            state = next_state
            if terminated or truncated:
                break

        episode_returns[episode_index] = episode_return
        episode_successes[episode_index] = float(episode_return > 0.0)
        epsilon = max(settings.minimum_epsilon, epsilon * settings.epsilon_decay)

    elapsed_seconds = time.perf_counter() - start_time
    policy = np.argmax(action_values, axis=1).astype(np.int64)
    evaluation = evaluate_policy(environment, policy, episode_count=1_000, seed=seed + 10_000)
    return QLearningResult(
        policy=policy,
        action_values=action_values,
        episode_returns=episode_returns,
        episode_successes=episode_successes,
        final_epsilon=epsilon,
        elapsed_seconds=elapsed_seconds,
        evaluation=evaluation,
    )


def run_q_learning(
    seed: int = 7,
    config: QLearningConfig | None = None,
    slippery: bool = True,
) -> QLearningResult:
    """Create, train, evaluate, and close a FrozenLake environment.

    Args:
        seed: Random seed shared by training and evaluation.
        config: Q-Learning parameters; uses documented defaults when omitted.
        slippery: Whether actions can drift to a neighboring direction.

    Returns:
        The complete ``QLearningResult`` for this run.
    """
    environment = make_env(seed=seed, slippery=slippery)
    try:
        return train_q_learning(environment, config=config, seed=seed)
    finally:
        environment.close()


def main() -> None:
    """Print the default Q-Learning result for command-line use."""
    result = run_q_learning()
    print("Q-LEARNING")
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
