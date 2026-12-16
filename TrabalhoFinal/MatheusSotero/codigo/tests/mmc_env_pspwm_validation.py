"""Validate MMCEnv with the solver's 1 kHz phase-shifted PSPWM pattern."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import MMC_equations as mmc
from MMCEnv import MMCEnv


def phase_shift_pwm(modulation_indices, sample_time, carrier_frequency):
    """Generate the solver's full-bridge PSPWM states at one control sample.

    Args:
        modulation_indices: One modulation index for each phase.
        sample_time: Current controller sample time in seconds.
        carrier_frequency: Carrier frequency in hertz.

    Returns:
        Switching states shaped as (phases, 2, N), with values -1, 0, or 1.
    """
    upper_reference = (1 - modulation_indices) / 2
    lower_reference = (1 + modulation_indices) / 2
    phase_shift = 2 * np.pi * np.arange(mmc.N) / mmc.N
    carrier_phase = 2 * np.pi * carrier_frequency * sample_time + phase_shift
    carrier = 2 * np.arccos(np.cos(carrier_phase)) / np.pi - 1

    states = np.zeros((mmc.phases, 2, mmc.N), dtype=int)
    states[:, 0, :] = (
        (upper_reference[:, None] > carrier).astype(int)
        - (-upper_reference[:, None] > carrier).astype(int)
    )
    states[:, 1, :] = (
        (lower_reference[:, None] > carrier).astype(int)
        - (-lower_reference[:, None] > carrier).astype(int)
    )
    return states


def main():
    """Run the PSPWM validation through MMCEnv and plot acquired signals."""
    time_step = 1e-6
    control_substeps = 50
    carrier_frequency = 1000
    maximum_time = 0.1
    modulation_amplitude = 0.7778174593052024

    env = MMCEnv(
        time_step=time_step,
        control_substeps=control_substeps,
        episode_duration=maximum_time,
    )
    env.reset()

    sample_times = []
    phase_outputs = []
    costs = []
    total_control_steps = env.episode_steps
    progress_interval = max(1, total_control_steps // 100)

    for control_step in range(total_control_steps):
        sample_time = control_step * env.control_interval
        modulation_indices = modulation_amplitude * np.sin(
            2 * np.pi * 60 * sample_time
            + np.array([0.0, -2 * np.pi / 3, 2 * np.pi / 3])
        )
        switching_states = phase_shift_pwm(
            modulation_indices, sample_time, carrier_frequency
        )
        action = switching_states.reshape(-1) + 1

        _, _, terminated, truncated, info = env.step(action)
        if terminated:
            raise RuntimeError("The environment terminated unexpectedly")

        sample_times.append(info["time"])
        phase_outputs.append(info["phase_outputs"])
        costs.append(info["costs"])

        completed_steps = control_step + 1
        if completed_steps % progress_interval == 0 or completed_steps == total_control_steps:
            progress = completed_steps / total_control_steps
            bar_length = 40
            filled_length = int(bar_length * progress)
            progress_bar = "=" * filled_length + " " * (bar_length - filled_length)
            print(
                f"\rSimulação MMCEnv + PSPWM 1 kHz: [{progress_bar}] {progress:.0%}",
                end="",
                flush=True,
            )

        if truncated:
            break

    print()
    sample_times = np.asarray(sample_times)
    phase_outputs = np.asarray(phase_outputs)
    costs = np.asarray(costs)

    _, axes = plt.subplots(mmc.phases, 1, sharex=True)
    for phase, axis in enumerate(axes):
        axis.plot(sample_times, phase_outputs[:, phase, 1], label="Corrente circulante")
        axis.plot(sample_times, phase_outputs[:, phase, 7], label="Corrente filtrada")
        axis.set_ylabel(f"Fase {phase + 1} (A)")
        axis.grid(True)
        axis.legend()
    axes[-1].set_xlabel("Tempo (s)")
    plt.suptitle("Corrente circulante e componente filtrada por fase")

    plots = [
        (2, "Corrente da carga (A)", "Correntes da carga por fase"),
        (0, "Tensão de saída (V)", "Tensões de saída por fase"),
        (5, "Tensão do braço superior (V)", "Tensões dos braços superiores por fase"),
        (6, "Tensão do braço inferior (V)", "Tensões dos braços inferiores por fase"),
    ]
    for output_index, ylabel, title in plots:
        plt.figure()
        for phase in range(mmc.phases):
            plt.plot(
                sample_times,
                phase_outputs[:, phase, output_index],
                label=f"Fase {phase + 1}",
            )
        plt.xlabel("Tempo (s)")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True)
        plt.legend()

    plt.figure()
    plt.step(sample_times, costs[:, 0], where="post", label="Ripple de tensão")
    plt.step(
        sample_times,
        costs[:, 1],
        where="post",
        label="Corrente circulante 2ª harmônica",
    )
    plt.xlabel("Tempo (s)")
    plt.ylabel("Custo indicador")
    plt.title("Custos de segurança por amostra do controlador")
    plt.ylim(-0.05, 1.05)
    plt.yticks([0, 1])
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()