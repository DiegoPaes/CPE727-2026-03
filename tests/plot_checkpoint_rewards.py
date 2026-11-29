"""Evaluate PPO-EAL checkpoints and plot their mean validation rewards."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
if str(PROJECT_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIRECTORY))

import main as project_main


def collect_checkpoint_rewards(checkpoint_directory):
    """Evaluate checkpoints and return their iterations and mean rewards.

    Args:
        checkpoint_directory: Directory containing PPO-EAL checkpoint files.

    Returns:
        A pair of lists containing checkpoint iterations and mean rewards.
    """
    checkpoint_directory = Path(checkpoint_directory)
    checkpoint_paths = sorted(
        checkpoint_directory.glob("ppo_eal_iteration_*.pt"),
        key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
    )
    if not checkpoint_paths:
        raise FileNotFoundError(
            f"Nenhum checkpoint encontrado em {checkpoint_directory}"
        )

    iterations = []
    mean_rewards = []
    for checkpoint_path in checkpoint_paths:
        iteration = int(checkpoint_path.stem.rsplit("_", 1)[-1])
        summary = project_main.validate_saved_actor(checkpoint_path)
        iterations.append(iteration)
        mean_rewards.append(summary["mean_reward"])
        print(
            f"Iteração {iteration}: "
            f"recompensa média = {summary['mean_reward']:.6f}",
            flush=True,
        )

    return iterations, mean_rewards


def main():
    """Evaluate all checkpoints and save a plot of their mean rewards."""
    parser = argparse.ArgumentParser(
        description=(
            "Avalia os checkpoints PPO-EAL e plota a recompensa média "
            "de validação."
        )
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_DIRECTORY / "checkpoints",
        help="Diretório dos checkpoints (padrão: checkpoints/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("checkpoint_mean_rewards.png"),
        help="Arquivo PNG de saída.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Exibe também a janela do gráfico.",
    )
    arguments = parser.parse_args()

    iterations, mean_rewards = collect_checkpoint_rewards(
        arguments.checkpoint_dir
    )

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(iterations, mean_rewards, marker="o", markersize=3)
    axis.set_title("Recompensa média por checkpoint")
    axis.set_xlabel("Iteração de treinamento")
    axis.set_ylabel("Recompensa média de validação")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.output, dpi=150)
    print(f"Gráfico salvo em: {arguments.output}")
    if arguments.show:
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()