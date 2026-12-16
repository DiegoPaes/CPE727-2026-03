"""Run an MMC simulation using an external phase-shift PWM controller."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import MMC_equations as mmc
from runge_kutta import RK4


def phase_shift_pwm(modulation_indices, step, dt, carrier_frequency):
    """Generate full-bridge switching states for all phases and submodules.

    Args:
        modulation_indices: One modulation index for each phase.
        step: Current simulation step.
        dt: Simulation time step in seconds.
        carrier_frequency: PWM carrier frequency in hertz.

    Returns:
        Switching states with shape (phases, 2, N), containing -1, 0, or 1.
    """
    time = step * dt
    upper_reference = modulation_indices
    lower_reference = -modulation_indices

    phase_shift = 2 * np.pi * np.arange(mmc.N) / mmc.N
    carrier_phase = 2 * np.pi * carrier_frequency * time + phase_shift
    carrier = np.arccos(np.cos(carrier_phase)) / np.pi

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
    """Run the simulation and plot its phase currents and voltages."""
    initial_time = 0.0
    state = mmc.x.copy()

    dt = 1e-6
    carrier_frequency = 2000
    maximum_time = 0.1
    modulation_amplitude = 0.66667

    time_values = []
    load_currents = []
    output_voltages = []
    upper_arm_voltages = []
    lower_arm_voltages = []

    total_steps = int(maximum_time / dt)
    progress_interval = max(1, total_steps // 100)
    simulation_time = initial_time

    for step in range(total_steps):
        modulation_indices = np.array(
            [
                modulation_amplitude * np.sin(2 * np.pi * 60 * step * dt),
                modulation_amplitude
                * np.sin(2 * np.pi * 60 * step * dt - 2 * np.pi / 3),
                modulation_amplitude
                * np.sin(2 * np.pi * 60 * step * dt + 2 * np.pi / 3),
            ]
        )

        mmc.switch_states = phase_shift_pwm(
            modulation_indices, step, dt, carrier_frequency
        ).reshape(-1)

        simulation_time, state = RK4(mmc.dxdt, simulation_time, state, dt)

        phase_outputs = mmc.y_out(None, state).reshape(mmc.phases, 7)
        time_values.append(simulation_time)
        load_currents.append(phase_outputs[:, 2].copy())
        output_voltages.append(phase_outputs[:, 0].copy())
        upper_arm_voltages.append(phase_outputs[:, 5].copy())
        lower_arm_voltages.append(phase_outputs[:, 6].copy())

        completed_steps = step + 1
        if completed_steps % progress_interval == 0 or completed_steps == total_steps:
            progress = completed_steps / total_steps
            bar_length = 40
            filled_length = int(bar_length * progress)
            progress_bar = "=" * filled_length + " " * (bar_length - filled_length)
            print(
                f"\rSimulação: [{progress_bar}] {progress:.0%}",
                end="",
                flush=True,
            )

    print()

    load_currents = np.array(load_currents)
    output_voltages = np.array(output_voltages)
    upper_arm_voltages = np.array(upper_arm_voltages)
    lower_arm_voltages = np.array(lower_arm_voltages)

    plots = [
        (load_currents, "Corrente da carga (A)", "Correntes da carga por fase"),
        (output_voltages, "Tensão de saída (V)", "Tensões de saída por fase"),
        (
            upper_arm_voltages,
            "Tensão do braço superior (V)",
            "Tensões dos braços superiores por fase",
        ),
        (
            lower_arm_voltages,
            "Tensão do braço inferior (V)",
            "Tensões dos braços inferiores por fase",
        ),
    ]

    for values, ylabel, title in plots:
        plt.figure()
        for phase in range(mmc.phases):
            plt.plot(time_values, values[:, phase], label=f"Fase {phase + 1}")
        plt.xlabel("Tempo (s)")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True)
        plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
