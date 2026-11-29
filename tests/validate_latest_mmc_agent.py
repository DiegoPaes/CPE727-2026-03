"""Validate the latest trained PPO-EAL MMC agent in inference mode."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

project_directory = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_directory))

import src.MMC_equations as mmc
from main import PPO_HYPERPARAMETERS
from src.MMCEnv import MMCEnv
from src.ppo_eal_networks import FlexibleActor, MLPActorBackbone


REFERENCE_AMPLITUDE = 100.0
REFERENCE_FREQUENCY = 60.0
REFERENCE_PHASE_DEGREES = 60.0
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


def balanced_phase_reference(time, amplitude, frequency, num_phases):
    """Generate balanced instantaneous current references for all phases.

    The common phase offset is configured by REFERENCE_PHASE_DEGREES.

    Args:
        time: Current simulation time in seconds.
        amplitude: Peak phase-current magnitude in amperes.
        frequency: Fundamental frequency in hertz.
        num_phases: Number of phase references to generate.

    Returns:
        NumPy vector containing one current reference per phase.
    """
    angular_frequency = 2 * np.pi * frequency
    phase_angles = -2 * np.pi * np.arange(num_phases) / num_phases
    return amplitude * np.sin(
        phase_angles
        + np.deg2rad(REFERENCE_PHASE_DEGREES)
        + angular_frequency * time
    )


def get_num_phases(checkpoint, model_path):
    """Determine and validate phase count from model metadata or dimensions.

    Args:
        checkpoint: Loaded model checkpoint dictionary.
        model_path: Path used to load the checkpoint.

    Returns:
        Number of phases represented by the saved model.

    Raises:
        ValueError: The checkpoint dimensions do not describe a supported MMC.
    """
    num_submodules = int(checkpoint["num_submodules"])
    observation_dim = int(checkpoint["observation_dim"])

    if "num_phases" in checkpoint:
        num_phases = int(checkpoint["num_phases"])
    elif "monofasico" in model_path.stem.lower():
        num_phases = 1
    elif "trifasico" in model_path.stem.lower():
        num_phases = 3
    else:
        num_phases, remainder = divmod(num_submodules, 2 * mmc.N)
        if remainder:
            raise ValueError(
                "Não foi possível inferir o número de fases do checkpoint"
            )

    if num_phases <= 0:
        raise ValueError("O checkpoint deve representar ao menos uma fase")
    if num_submodules != 2 * mmc.N * num_phases:
        raise ValueError(
            "Número de fases incompatível com a quantidade de submódulos"
        )
    include_current_reference = checkpoint.get(
        "include_current_reference_in_observation"
    )
    if include_current_reference is None:
        valid_observation_dims = {
            2 * num_phases + num_submodules,
            3 * num_phases + num_submodules,
        }
        if observation_dim not in valid_observation_dims:
            raise ValueError(
                "Dimensão de observação incompatível com o número de fases"
            )
    else:
        if not isinstance(include_current_reference, bool):
            raise ValueError(
                "Metadata include_current_reference_in_observation inválida"
            )
        observation_components = 3 if include_current_reference else 2
        expected_observation_dim = (
            observation_components * num_phases + num_submodules
        )
        if observation_dim != expected_observation_dim:
            raise ValueError(
                "Dimensão de observação incompatível com o número de fases"
            )
    return num_phases


def main():
    """Load the latest agent, simulate 0.1 seconds, and plot the results."""
    model_path = find_latest_model()
    #model_path = "../models/ppo_eal_mmc_monofasico_20261127_141349_default.pt"
    print(f"Modelo selecionado: {model_path}", flush=True)

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    observation_dim = int(checkpoint["observation_dim"])
    num_submodules = int(checkpoint["num_submodules"])
    num_phases = get_num_phases(checkpoint, model_path)
    hyperparameters = checkpoint.get(
        "ppo_hyperparameters", PPO_HYPERPARAMETERS
    )
    amplitude = REFERENCE_AMPLITUDE
    frequency = REFERENCE_FREQUENCY

    actor = FlexibleActor(
        num_submodules,
        MLPActorBackbone(
            observation_dim,
            hidden_dims=[hyperparameters["actor_width"]]
            * hyperparameters["actor_depth"],
            activation_fn=hyperparameters["actor_activation"],
        ),
    )
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()

    env = MMCEnv(
        episode_duration=VALIDATION_DURATION,
        num_phases=num_phases,
        include_current_reference_in_observation=checkpoint.get(
            "include_current_reference_in_observation",
            observation_dim == 3 * num_phases + num_submodules,
        ),
        voltage_ripple_limit=checkpoint.get("voltage_ripple_limit", 0.01),
        circulating_current_limit_pu=checkpoint.get(
            "circulating_current_limit_pu", 0.05
        ),
    )
    observation, _ = env.reset(
        options={
            "current_reference": balanced_phase_reference(
                0.0, amplitude, frequency, num_phases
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
                balanced_phase_reference(
                    sample_time, amplitude, frequency, num_phases
                )
            )

            state = torch.as_tensor(
                observation, dtype=torch.float32, device="cpu"
            )
            action, _, _ = actor.get_action_and_value(state, action=None)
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
            for phase in range(num_phases)
        ),
        flush=True,
    )

    _, axes = plt.subplots(
        num_phases, 1, sharex=True, squeeze=False
    )
    axes = axes[:, 0]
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
    plt.suptitle("Rastreamento das correntes por fase em inferência")

    plt.figure()
    for phase in range(num_phases):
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

    _, axes = plt.subplots(
        num_phases, 1, sharex=True, squeeze=False
    )
    axes = axes[:, 0]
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
        for phase in range(num_phases):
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
