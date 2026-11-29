"""Plot PPO-EAL rollout rewards, evaluating legacy checkpoints if needed."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import torch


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
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if "rollout_reward" in checkpoint:
            mean_reward = float(checkpoint["rollout_reward"])
        else:
            summary = project_main.validate_saved_actor(checkpoint_path)
            mean_reward = summary["mean_reward"]
        iterations.append(iteration)
        mean_rewards.append(mean_reward)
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
            "Plota a recompensa média dos rollouts PPO-EAL; checkpoints "
            "antigos são avaliados no ambiente."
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
    axis.set_ylabel("Recompensa média do rollout")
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