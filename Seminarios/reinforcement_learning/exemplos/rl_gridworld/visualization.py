"""Matplotlib figures used by the Streamlit interface and CLI examples."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from numpy.typing import NDArray

from rl_utils import DEFAULT_MAP_SIZE, policy_grid

FROZEN_LAKE_TILES: tuple[str, ...] = (
    "SFFF",
    "FHFH",
    "FFFH",
    "HFFG",
)


def plot_policy(policy: NDArray[np.integer]) -> Figure:
    """Draw a policy over the 4×4 FrozenLake map.

    Args:
        policy: Flattened array mapping each state to an action index.

    Returns:
        A Matplotlib figure with tile labels and policy arrows.
    """
    arrows = policy_grid(policy, map_size=DEFAULT_MAP_SIZE)
    figure, axis = plt.subplots(figsize=(5.0, 5.0))
    tile_colors = {"S": "#d8eef8", "F": "#ffffff", "H": "#454b55", "G": "#cdebd3"}

    for row in range(DEFAULT_MAP_SIZE):
        for column in range(DEFAULT_MAP_SIZE):
            tile = FROZEN_LAKE_TILES[row][column]
            axis.add_patch(
                Rectangle(
                    (column, row),
                    1,
                    1,
                    facecolor=tile_colors[tile],
                    edgecolor="#727780",
                    linewidth=1.2,
                )
            )
            label = {"S": "Start", "H": "Hole", "G": "Goal"}.get(tile, "")
            action_symbol = "" if tile in {"H", "G"} else arrows[row, column]
            axis.text(
                column + 0.5,
                row + 0.5,
                f"{label}\n{action_symbol}".strip(),
                ha="center",
                va="center",
                color="white" if tile == "H" else "#1f2937",
                fontsize=11,
                fontweight="bold" if tile != "F" else "normal",
            )

    axis.set(xlim=(0, DEFAULT_MAP_SIZE), ylim=(DEFAULT_MAP_SIZE, 0), aspect="equal")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title("Learned policy")
    figure.tight_layout()
    return figure


def plot_state_values(state_values: NDArray[np.float64]) -> Figure:
    """Draw state values as a heat map on the FrozenLake board.

    Args:
        state_values: Flattened values, one for each of the 16 map cells.

    Returns:
        A Matplotlib heat-map figure.
    """
    values = np.asarray(state_values, dtype=np.float64).reshape(DEFAULT_MAP_SIZE, DEFAULT_MAP_SIZE)
    figure, axis = plt.subplots(figsize=(5.0, 4.0))
    image = axis.imshow(values, cmap="viridis")
    for row in range(DEFAULT_MAP_SIZE):
        for column in range(DEFAULT_MAP_SIZE):
            axis.text(
                column, row, f"{values[row, column]:.2f}", ha="center", va="center", color="white"
            )
    axis.set_title("State values")
    axis.set_xticks([])
    axis.set_yticks([])
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    return figure


def _plot_smoothed_series(axis: Axes, values: NDArray[np.float64], label: str) -> None:
    """Add a moving-mean line to an existing axis.

    Args:
        axis: Matplotlib axis that receives the line and labels.
        values: Episode-level observations to smooth.
        label: Legend text identifying the observation series.
    """
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        return
    window_size = min(200, data.size)
    moving_mean = np.convolve(data, np.ones(window_size) / window_size, mode="valid")
    episode_numbers = np.arange(window_size, data.size + 1)
    axis.plot(episode_numbers, moving_mean, label=f"{label} (moving mean, n={window_size})")
    axis.set_xlabel("Episode")
    axis.grid(alpha=0.25)
    axis.legend(loc="best")


def plot_learning_curves(
    episode_returns: NDArray[np.float64],
    episode_successes: NDArray[np.float64],
) -> Figure:
    """Plot episode return and success rate using a moving mean.

    Args:
        episode_returns: Undiscounted return from each training episode.
        episode_successes: Binary success indicator for each episode.

    Returns:
        A figure with return and success-rate panels.
    """
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    _plot_smoothed_series(axes[0], episode_returns, "Return")
    axes[0].set_title("Episode return")
    _plot_smoothed_series(axes[1], episode_successes, "Success rate")
    axes[1].set_title("Success rate")
    axes[1].set_ylim(-0.05, 1.05)
    figure.tight_layout()
    return figure


def plot_loss_curve(mean_losses: NDArray[np.float64]) -> Figure:
    """Plot DQN's mean minibatch loss for each training episode.

    Args:
        mean_losses: Per-episode mean losses; non-finite entries are skipped.

    Returns:
        A Matplotlib figure showing the loss over time.
    """
    losses = np.asarray(mean_losses, dtype=np.float64)
    valid_mask = np.isfinite(losses)
    figure, axis = plt.subplots(figsize=(7.0, 3.5))
    axis.plot(np.flatnonzero(valid_mask) + 1, losses[valid_mask], color="#e39b3f")
    axis.set(title="DQN training loss", xlabel="Episode", ylabel="Smooth L1 loss")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    return figure
