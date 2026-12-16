"""Shared types and helpers for the FrozenLake examples."""

import random
from dataclasses import dataclass
from typing import cast

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Discrete
from numpy.typing import NDArray

FrozenLakeEnvironment = gym.Env

ACTION_SYMBOLS: tuple[str, ...] = ("←", "↓", "→", "↑")
DEFAULT_MAP_SIZE = 4


@dataclass(frozen=True)
class Evaluation:
    """Aggregate performance of a policy over complete episodes."""

    success_rate: float
    mean_return: float
    mean_episode_length: float


def make_env(seed: int = 0, slippery: bool = True) -> FrozenLakeEnvironment:
    """Create and seed the seminar's 4×4 FrozenLake environment.

    Args:
        seed: Seed used for the initial reset and the discrete action space.
        slippery: Whether intended actions can drift to a neighboring direction.

    Returns:
        An initialized Gymnasium FrozenLake environment. The caller owns and must
        close the returned environment.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")

    environment = gym.make(
        "FrozenLake-v1",
        map_name="4x4",
        is_slippery=slippery,
    )
    environment.reset(seed=seed)
    environment.action_space.seed(seed)
    return environment


def evaluate_policy(
    environment: FrozenLakeEnvironment,
    policy: NDArray[np.integer],
    episode_count: int = 500,
    seed: int = 10_000,
) -> Evaluation:
    """Evaluate a fixed policy on independently seeded episodes.

    Args:
        environment: Open Gymnasium environment used for evaluation.
        policy: Array mapping each discrete state to an action index.
        episode_count: Number of episodes to run; must be positive.
        seed: Seed for the first episode; subsequent episodes use consecutive seeds.

    Returns:
        Success fraction, mean undiscounted return, and mean episode length.

    Raises:
        ValueError: If ``episode_count`` is not positive.
    """
    if episode_count <= 0:
        raise ValueError("episode_count must be greater than zero")
    observation_space, action_space = discrete_spaces(environment)
    actions = np.asarray(policy, dtype=np.int64)
    if actions.shape != (observation_space.n,):
        raise ValueError(f"policy must contain one action for each of {observation_space.n} states")
    if np.any((actions < 0) | (actions >= action_space.n)):
        raise ValueError("policy contains an invalid action index")

    returns: list[float] = []
    episode_lengths: list[int] = []

    for episode_index in range(episode_count):
        state, _ = environment.reset(seed=seed + episode_index)
        episode_return = 0.0
        episode_length = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = int(actions[state])
            state, reward, terminated, truncated, _ = environment.step(action)
            episode_return += float(reward)
            episode_length += 1

        returns.append(episode_return)
        episode_lengths.append(episode_length)

    return Evaluation(
        success_rate=float(np.mean(np.asarray(returns) > 0.0)),
        mean_return=float(np.mean(returns)),
        mean_episode_length=float(np.mean(episode_lengths)),
    )


def policy_grid(policy: NDArray[np.integer], map_size: int = DEFAULT_MAP_SIZE) -> NDArray[np.str_]:
    """Format a flattened discrete policy as a two-dimensional arrow grid.

    Args:
        policy: One action index for each cell in the map.
        map_size: Number of rows and columns in the square map.

    Returns:
        A string array with action symbols arranged in map order.

    Raises:
        ValueError: If the policy size or action indices are invalid.
    """
    if map_size <= 0:
        raise ValueError("map_size must be positive")
    actions = np.asarray(policy, dtype=np.int64)
    expected_state_count = map_size * map_size
    if actions.size != expected_state_count:
        raise ValueError(f"Expected {expected_state_count} actions, got {actions.size}")
    if np.any((actions < 0) | (actions >= len(ACTION_SYMBOLS))):
        raise ValueError("Policy contains an invalid action index")
    return np.asarray(ACTION_SYMBOLS)[actions.reshape(map_size, map_size)]


def set_seed(seed: int) -> None:
    """Seed Python's and NumPy's global random number generators.

    Args:
        seed: Non-negative seed value used by both generators.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")
    random.seed(seed)
    np.random.seed(seed)


def discrete_spaces(environment: FrozenLakeEnvironment) -> tuple[Discrete, Discrete]:
    """Return and validate the environment's discrete observation and action spaces.

    Args:
        environment: Environment whose spaces should be inspected.

    Returns:
        The observation space followed by the action space.

    Raises:
        TypeError: If either space is not a Gymnasium ``Discrete`` space.
    """
    observation_space = cast(Discrete, environment.observation_space)
    action_space = cast(Discrete, environment.action_space)
    if not isinstance(observation_space, Discrete) or not isinstance(action_space, Discrete):
        raise TypeError("FrozenLake requires discrete observation and action spaces")
    return observation_space, action_space
