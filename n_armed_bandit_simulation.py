"""Simulacao do problema do bandido de n bracos."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np


PROGRESS_BAR_WIDTH = 30


def print_progress(label: str, step: int, total_steps: int) -> None:
    completed_width = int(PROGRESS_BAR_WIDTH * step / total_steps)
    bar = "#" * completed_width + "-" * (PROGRESS_BAR_WIDTH - completed_width)
    percentage = 100 * step / total_steps
    print(
        f"\r{label}: [{bar}] {percentage:5.1f}% | passo {step}/{total_steps}",
        end="",
        flush=True,
    )


@dataclass(frozen=True)
class Algorithm:
    name: str
    epsilon: float = 0.0
    initial_value: float = 0.0
    alpha: float | None = None
    ucb_coefficient: float | None = None


def select_action(
    estimates: np.ndarray,
    action_counts: np.ndarray,
    step: int,
    epsilon: float,
    rng: np.random.Generator,
    ucb_coefficient: float | None,
) -> np.ndarray:
    task_count = estimates.shape[0]

    if ucb_coefficient is not None:
        exploration = ucb_coefficient * np.sqrt(np.log(step + 1) / (action_counts + 1e-12))
        return np.argmax(estimates + exploration, axis=1)

    greedy_actions = np.argmax(estimates, axis=1)
    random_actions = rng.integers(estimates.shape[1], size=task_count)
    explore = rng.random(task_count) < epsilon
    return np.where(explore, random_actions, greedy_actions)


def run_value_based(
    true_values: np.ndarray,
    algorithm: Algorithm,
    rng: np.random.Generator,
    time_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    task_count, action_count = true_values.shape
    estimates = np.full_like(true_values, algorithm.initial_value)
    action_counts = np.zeros_like(estimates)
    rewards = np.empty((time_steps, task_count))
    optimal = np.empty((time_steps, task_count), dtype=bool)

    optimal_actions = np.argmax(true_values, axis=1)

    for step in range(time_steps):
        actions = select_action(
            estimates,
            action_counts,
            step,
            algorithm.epsilon,
            rng,
            algorithm.ucb_coefficient,
        )
        rewards[step] = rng.normal(true_values[np.arange(task_count), actions])
        optimal[step] = actions == optimal_actions

        action_counts[np.arange(task_count), actions] += 1
        if algorithm.alpha is None:
            step_sizes = 1.0 / action_counts[np.arange(task_count), actions]
        else:
            step_sizes = algorithm.alpha
        estimates[np.arange(task_count), actions] += step_sizes * (
            rewards[step] - estimates[np.arange(task_count), actions]
        )
        print_progress(algorithm.name, step + 1, time_steps)

    return rewards.mean(axis=1), optimal.mean(axis=1)


def softmax(preferences: np.ndarray) -> np.ndarray:
    shifted = preferences - preferences.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def run_gradient_bandit(
    true_values: np.ndarray,
    alpha: float,
    rng: np.random.Generator,
    time_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    task_count, action_count = true_values.shape
    preferences = np.zeros_like(true_values)
    baseline = np.zeros(task_count)
    reward_count = np.zeros(task_count)
    rewards = np.empty((time_steps, task_count))
    optimal = np.empty((time_steps, task_count), dtype=bool)
    optimal_actions = np.argmax(true_values, axis=1)

    for step in range(time_steps):
        probabilities = softmax(preferences)
        actions = np.array(
            [rng.choice(action_count, p=probabilities[index]) for index in range(task_count)]
        )
        rewards[step] = rng.normal(true_values[np.arange(task_count), actions])
        optimal[step] = actions == optimal_actions

        reward_count += 1
        baseline += (rewards[step] - baseline) / reward_count
        advantages = rewards[step] - baseline
        selected_probabilities = probabilities[np.arange(task_count), actions]
        preferences[np.arange(task_count), actions] += (
            alpha * advantages * (1.0 - selected_probabilities)
        )
        unselected_mask = np.ones_like(preferences, dtype=bool)
        unselected_mask[np.arange(task_count), actions] = False
        preferences[unselected_mask] -= (
            alpha
            * advantages[:, np.newaxis].repeat(action_count, axis=1)[unselected_mask]
            * probabilities[unselected_mask]
        )
        print_progress("gradiente (alpha=0.1)", step + 1, time_steps)

    return rewards.mean(axis=1), optimal.mean(axis=1)


def run_experiment(
    seed: int,
    task_count: int,
    time_steps: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    true_values = rng.normal(size=(task_count, 10))

    algorithms = (
        Algorithm("epsilon-greedy (e=0.1)", epsilon=0.1),
        Algorithm("guloso (e=0)", epsilon=0.0),
        Algorithm("otimista (Q1=5)", epsilon=0.0, initial_value=5.0, alpha=0.1),
        Algorithm("UCB (c=2)", ucb_coefficient=2.0),
    )

    results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for algorithm in algorithms:
        rewards, optimal = run_value_based(true_values, algorithm, rng, time_steps)
        results[algorithm.name] = (rewards, optimal)
        print()

    gradient_rewards, gradient_optimal = run_gradient_bandit(
        true_values, alpha=0.1, rng=rng, time_steps=time_steps
    )
    results["gradiente (alpha=0.1)"] = (gradient_rewards, gradient_optimal)
    print()
    return results


def plot_results(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: str | None,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "Matplotlib nao esta instalado. Execute com --no-plot ou instale matplotlib."
        ) from error

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)

    for name, (rewards, optimal) in results.items():
        cumulative_rewards = np.cumsum(rewards)
        axes[0].plot(rewards, label=name)
        axes[1].plot(cumulative_rewards, label=name)
        axes[2].plot(100.0 * optimal, label=name)

    axes[0].set_title("Recompensa media")
    axes[0].set_xlabel("Passos")
    axes[0].set_ylabel("Recompensa")
    axes[1].set_title("Recompensa acumulada")
    axes[1].set_xlabel("Passos")
    axes[1].set_ylabel("Recompensa acumulada")
    axes[2].set_title("Acao otima")
    axes[2].set_xlabel("Passos")
    axes[2].set_ylabel("Escolhas otimas (%)")
    axes[2].set_ylim(0.0, 100.0)
    axes[0].grid(alpha=0.25)
    axes[1].grid(alpha=0.25)
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="lower right", fontsize="small")
    figure.tight_layout()

    if output_path:
        figure.savefig(output_path, dpi=150)
    else:
        plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=2000, help="Tarefas independentes")
    parser.add_argument("--steps", type=int, default=1000, help="Passos por tarefa")
    parser.add_argument("--seed", type=int, default=2026, help="Semente aleatoria")
    parser.add_argument("--plot", type=str, default=None, help="Arquivo da figura (PNG, PDF etc.)")
    parser.add_argument("--no-plot", action="store_true", help="Nao abrir ou salvar a figura")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.tasks < 1:
        raise ValueError("--tasks deve ser pelo menos 1")
    if args.steps < 1:
        raise ValueError("--steps deve ser pelo menos 1")

    results = run_experiment(args.seed, args.tasks, args.steps)
    print(f"Concluidas {args.tasks} tarefas com {args.steps} passos cada.")
    for name, (rewards, optimal) in results.items():
        print(f"{name}: recompensa final={rewards[-1]:.3f}, acao otima final={optimal[-1]:.1%}")

    if not args.no_plot:
        plot_results(results, args.plot)


if __name__ == "__main__":
    main()
