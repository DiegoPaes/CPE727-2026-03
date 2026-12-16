"""Model-based Value Iteration for Gymnasium's 4×4 FrozenLake."""

import time
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from rl_utils import (
    Evaluation,
    FrozenLakeEnvironment,
    discrete_spaces,
    evaluate_policy,
    make_env,
    policy_grid,
)

Transition = tuple[float, int, float, bool]


@dataclass(frozen=True)
class ValueIterationConfig:
    """Convergence and discount parameters for Value Iteration.

    Attributes:
        discount_factor: Weight applied to future rewards, in the interval [0, 1].
        tolerance: Stop when the largest state-value update falls below this threshold.
        maximum_iterations: Hard limit that prevents an unbounded planning loop.
    """

    discount_factor: float = 0.99
    tolerance: float = 1e-10
    maximum_iterations: int = 100_000

    def __post_init__(self) -> None:
        if not 0.0 <= self.discount_factor <= 1.0:
            raise ValueError("discount_factor must be between 0 and 1")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        if self.maximum_iterations <= 0:
            raise ValueError("maximum_iterations must be positive")


@dataclass(frozen=True)
class ValueIterationResult:
    """Optimal values, greedy policy, and convergence information.

    Attributes:
        policy: Greedy action index for each discrete state.
        state_values: Estimated optimal value for each state.
        iteration_count: Number of Bellman updates performed.
        converged: Whether the update tolerance was reached before the iteration limit.
        elapsed_seconds: Time spent computing the policy, excluding evaluation.
        evaluation: Performance of the policy over seeded episodes.
    """

    policy: NDArray[np.int64]
    state_values: NDArray[np.float64]
    iteration_count: int
    converged: bool
    elapsed_seconds: float
    evaluation: Evaluation


def _transition_model(environment: FrozenLakeEnvironment) -> dict[int, dict[int, list[Transition]]]:
    """Access FrozenLake's transition model with a concrete local type.

    Args:
        environment: Environment whose unwrapped instance exposes ``P``.

    Returns:
        Mapping from state and action indices to transition outcomes.

    Raises:
        TypeError: If the environment does not expose a transition model.
    """
    model = getattr(environment.unwrapped, "P", None)
    if model is None:
        raise TypeError("The environment does not expose a transition model")
    return cast(dict[int, dict[int, list[Transition]]], model)


def _action_value(
    transitions: list[Transition],
    state_values: NDArray[np.float64],
    discount_factor: float,
) -> float:
    """Compute the expected one-step return for a state-action pair.

    Args:
        transitions: Possible outcomes, each represented by probability, next state,
            reward, and terminal flag.
        state_values: Current value estimate for every state.
        discount_factor: Weight applied to the next state's value.

    Returns:
        The expected Bellman return for the action.
    """
    return sum(
        probability * (reward + discount_factor * (0.0 if terminated else state_values[next_state]))
        for probability, next_state, reward, terminated in transitions
    )


def solve_value_iteration(
    environment: FrozenLakeEnvironment,
    config: ValueIterationConfig | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.float64], int, bool]:
    """Compute an optimal policy using the known environment model.

    The update is ``V(s) = max_a sum_s' P(s'|s,a) [r + gamma V(s')]``.
    A terminal transition has no future-state contribution.

    Args:
        environment: Discrete environment exposing a FrozenLake transition model.
        config: Discount, convergence tolerance, and iteration limit. Defaults to
            ``ValueIterationConfig`` when omitted.

    Returns:
        A tuple containing the greedy policy, state values, update count, and whether
        the requested tolerance was reached.
    """
    settings = config or ValueIterationConfig()
    observation_space, action_space = discrete_spaces(environment)
    transition_model = _transition_model(environment)
    state_values = np.zeros(observation_space.n, dtype=np.float64)

    converged = False
    for iteration_count in range(1, settings.maximum_iterations + 1):
        completed_iterations = iteration_count
        updated_values = state_values.copy()
        for state in range(observation_space.n):
            updated_values[state] = max(
                _action_value(
                    transition_model[state][action],
                    state_values,
                    settings.discount_factor,
                )
                for action in range(action_space.n)
            )

        maximum_change = float(np.max(np.abs(updated_values - state_values)))
        state_values = updated_values
        if maximum_change < settings.tolerance:
            converged = True
            break
    else:
        completed_iterations = settings.maximum_iterations

    policy = np.zeros(observation_space.n, dtype=np.int64)
    for state in range(observation_space.n):
        action_values = [
            _action_value(
                transition_model[state][action],
                state_values,
                settings.discount_factor,
            )
            for action in range(action_space.n)
        ]
        policy[state] = int(np.argmax(action_values))

    return policy, state_values, completed_iterations, converged


def run_value_iteration(
    seed: int = 7,
    config: ValueIterationConfig | None = None,
    evaluation_episode_count: int = 1_000,
    slippery: bool = True,
) -> ValueIterationResult:
    """Solve FrozenLake and evaluate the resulting policy.

    Args:
        seed: Seed for environment transitions and policy evaluation.
        config: Value Iteration parameters; uses documented defaults when omitted.
        evaluation_episode_count: Number of episodes used to estimate policy quality.
        slippery: Whether actions can drift to a neighboring direction.

    Returns:
        State values, the greedy policy, convergence details, and evaluation metrics.
    """
    environment = make_env(seed=seed, slippery=slippery)
    start_time = time.perf_counter()
    try:
        policy, state_values, iteration_count, converged = solve_value_iteration(
            environment,
            config,
        )
        elapsed_seconds = time.perf_counter() - start_time
        evaluation = evaluate_policy(
            environment,
            policy,
            episode_count=evaluation_episode_count,
            seed=seed + 10_000,
        )
    finally:
        environment.close()

    return ValueIterationResult(
        policy=policy,
        state_values=state_values,
        iteration_count=iteration_count,
        converged=converged,
        elapsed_seconds=elapsed_seconds,
        evaluation=evaluation,
    )


def main() -> None:
    """Print the default Value Iteration result for command-line use."""
    result = run_value_iteration()
    print("VALUE ITERATION")
    print(f"Iterations: {result.iteration_count} | Runtime: {result.elapsed_seconds:.4f} s")
    print(
        f"Success rate: {result.evaluation.success_rate:.3f} | "
        f"Mean return: {result.evaluation.mean_return:.3f} | "
        f"Mean steps: {result.evaluation.mean_episode_length:.2f}"
    )
    print("Policy (← ↓ → ↑):\n", policy_grid(result.policy))
    print("State values:\n", result.state_values.reshape(4, 4).round(3))


if __name__ == "__main__":
    main()
