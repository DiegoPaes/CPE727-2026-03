"""Validate the latest trained PPO-EAL MMC agent in inference mode."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

project_directory = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_directory))

import src.MMC_equations as mmc
from src.MMCEnv import MMCEnv
from src.ppo_eal_networks import FlexibleActor, MLPActorBackbone


REFERENCE_DEFAULT_AMPLITUDE = 100.0
REFERENCE_DEFAULT_FREQUENCY = 60.0
VALIDATION_DURATION = 0.1


def find_latest_model():
    """Find the most recently modified PPO-EAL model file.

    Returns:
        Path to the latest model in ``models``.

    Raises:
        FileNotFoundError: No model file is available.
    """
    project_directory = Path(__file__).resolve().parents[1]
    models_directory = project_directory / "models"
    model_files = list(models_directory.glob("*.pt"))
    if not model_files:
        raise FileNotFoundError(
            f"Nenhum modelo encontrado em {models_directory}"
        )
    return max(model_files, key=lambda path: path.stat().st_mtime)


def balanced_three_phase_reference(time, amplitude, frequency):
    """Generate an instantaneous balanced three-phase current reference.

    Args:
        time: Current simulation time in seconds.
        amplitude: Peak phase-current magnitude in amperes.
        frequency: Fundamental frequency in hertz.

    Returns:
        NumPy vector containing phase-a, phase-b, and phase-c currents.
    """
    angular_frequency = 2 * np.pi * frequency
    return amplitude * np.sin(
        np.array([0.0, -2 * np.pi / 3, 2 * np.pi / 3])
        + angular_frequency * time
    )


def main():
    """Load the latest agent, simulate 0.1 seconds, and plot the results."""
    model_path = find_latest_model()
    print(f"Modelo selecionado: {model_path}", flush=True)

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    observation_dim = int(checkpoint["observation_dim"])
    num_submodules = int(checkpoint["num_submodules"])
    amplitude = float(
        checkpoint.get("reference_amplitude", REFERENCE_DEFAULT_AMPLITUDE)
    )
    frequency = float(
        checkpoint.get("reference_frequency", REFERENCE_DEFAULT_FREQUENCY)
    )

    actor = FlexibleActor(
        num_submodules,
        MLPActorBackbone(
            observation_dim,
            hidden_dims=[256, 256, 256, 256, 256],
        ),
    )
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()

    env = MMCEnv(episode_duration=VALIDATION_DURATION)
    observation, _ = env.reset(
        options={
            "current_reference": balanced_three_phase_reference(
                0.0, amplitude, frequency
            )
        }
    )

    sample_times = []
    phase_outputs = []
    references = []
    costs = []
    capacitor_voltage_ripples = []

    total_control_steps = env.episode_steps
    progress_interval = max(1, total_control_steps // 100)

    with torch.no_grad():
        for control_step in range(total_control_steps):
            sample_time = env._simulation_time
            env.set_current_reference(
                balanced_three_phase_reference(
                    sample_time, amplitude, frequency
                )
            )

            state = torch.as_tensor(
                observation, dtype=torch.float32, device="cpu"
            )
            logits = actor(state).squeeze(0)
            action = logits.argmax(dim=-1)
            action_array = action.detach().cpu().numpy()

            observation, _, terminated, truncated, info = env.step(
                action_array
            )
            sample_times.append(info["time"])
            phase_outputs.append(info["phase_outputs"])
            references.append(info["current_reference"])
            costs.append(info["costs"])

            capacitor_voltages = env._state[:env.num_cells]
            capacitor_voltage_ripples.append(
                np.max(
                    np.abs(capacitor_voltages - mmc.Vc0)
                    / mmc.Vc0
                )
            )

            completed_steps = control_step + 1
            if (
                completed_steps % progress_interval == 0
                or completed_steps == total_control_steps
            ):
                progress = completed_steps / total_control_steps
                bar_length = 40
                filled_length = int(bar_length * progress)
                progress_bar = "=" * filled_length
                print(
                    "\rSimulação inferência: "
                    f"[{progress_bar:<40}] {progress:.0%}",
                    end="",
                    flush=True,
                )

            if terminated or truncated:
                break

    print()

    sample_times = np.asarray(sample_times)
    phase_outputs = np.asarray(phase_outputs)
    references = np.asarray(references)
    costs = np.asarray(costs)
    capacitor_voltage_ripples = np.asarray(capacitor_voltage_ripples)

    load_currents = phase_outputs[:, :, 2]
    tracking_errors = references - load_currents

    rms_tracking_error = np.sqrt(np.mean(tracking_errors ** 2, axis=0))
    print(
        "Erro RMS por fase (A): "
        + ", ".join(
            f"Fase {phase + 1}: {rms_tracking_error[phase]:.6f}"
            for phase in range(3)
        ),
        flush=True,
    )

    _, axes = plt.subplots(3, 1, sharex=True)
    for phase, axis in enumerate(axes):
        axis.plot(
            sample_times,
            references[:, phase],
            "--",
            label="Referência",
        )
        axis.plot(
            sample_times,
            load_currents[:, phase],
            label="Corrente medida",
        )
        axis.set_ylabel(f"Fase {phase + 1} (A)")
        axis.grid(True)
        axis.legend()
    axes[-1].set_xlabel("Tempo (s)")
    plt.suptitle("Rastreamento das correntes trifásicas em inferência")

    plt.figure()
    for phase in range(3):
        plt.plot(
            sample_times,
            tracking_errors[:, phase],
            label=f"Fase {phase + 1}",
        )
    plt.xlabel("Tempo (s)")
    plt.ylabel("Erro de rastreamento (A)")
    plt.title("Erro instantâneo entre referência e corrente de carga")
    plt.grid(True)
    plt.legend()

    _, axes = plt.subplots(3, 1, sharex=True)
    for phase, axis in enumerate(axes):
        axis.plot(
            sample_times,
            phase_outputs[:, phase, 1],
            label="Corrente circulante",
        )
        axis.plot(
            sample_times,
            phase_outputs[:, phase, 7],
            label="Componente filtrada",
        )
        axis.set_ylabel(f"Fase {phase + 1} (A)")
        axis.grid(True)
        axis.legend()
    axes[-1].set_xlabel("Tempo (s)")
    plt.suptitle("Correntes circulantes por fase")

    plots = [
        (0, "Tensão de saída (V)", "Tensões de saída por fase"),
        (5, "Tensão do braço superior (V)", "Braços superiores por fase"),
        (6, "Tensão do braço inferior (V)", "Braços inferiores por fase"),
    ]
    for output_index, ylabel, title in plots:
        plt.figure()
        for phase in range(3):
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
    plt.plot(
        sample_times,
        capacitor_voltage_ripples,
        label="Ripple máximo relativo",
    )
    plt.xlabel("Tempo (s)")
    plt.ylabel("Ripple relativo")
    plt.title("Ripple máximo nos capacitores dos submódulos")
    plt.grid(True)
    plt.legend()

    plt.figure()
    plt.step(
        sample_times,
        costs[:, 0],
        where="post",
        label="Ripple de tensão",
    )
    plt.step(
        sample_times,
        costs[:, 1],
        where="post",
        label="Corrente circulante 2ª harmônica",
    )
    plt.xlabel("Tempo (s)")
    plt.ylabel("Custo indicador")
    plt.title("Custos de segurança por amostra do agente")
    plt.ylim(-0.05, 1.05)
    plt.yticks([0, 1])
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
