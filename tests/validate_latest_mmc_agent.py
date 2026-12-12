"""Validate the latest trained PPO-EAL MMC agent in inference mode."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

project_directory = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_directory))

import src.MMC_equations as mmc
from main import (
    ARM_INDUCTANCE,
    ARM_RESISTANCE,
    CAPACITANCE,
    CURRENT_BASE,
    DC_LINK_VOLTAGE,
    FILTER_INDUCTANCE,
    FILTER_RESISTANCE,
    REFERENCE_AMPLITUDE,
    REFERENCE_FREQUENCY,
    REFERENCE_PHASE_DEGREES,
    SEED,
    VALIDATION_DURATION,
    VOLTAGE_BASE,
    SinusoidalReference,
    create_validation_env,
    load_actor_from_checkpoint,
    set_random_seed,
)
from src.ppo_eal_training import greedy_action

USE_MAIN_ELECTRICAL_PARAMETERS = True # define se os parâmetros elétricos devem ser carregados de main.py ou do checkpoint do modelo salvo
# Acao mais provavel em cada passo, como no C Block do PSIM
USE_DETERMINISTIC_ACTIONS = True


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


def apply_main_electrical_parameters(checkpoint):
    """Return a checkpoint copy configured with electrical values from main.py.

    Args:
        checkpoint: Loaded model checkpoint dictionary.

    Returns:
        Checkpoint copy with electrical parameters from main.py.
    """
    validation_checkpoint = checkpoint.copy()
    validation_checkpoint.update(
        {
            "dc_link_voltage": DC_LINK_VOLTAGE,
            "capacitance": CAPACITANCE,
            "arm_resistance": ARM_RESISTANCE,
            "arm_inductance": ARM_INDUCTANCE,
            "filter_resistance": FILTER_RESISTANCE,
            "filter_inductance": FILTER_INDUCTANCE,
            "current_base": CURRENT_BASE,
            "voltage_base": VOLTAGE_BASE,
        }
    )
    return validation_checkpoint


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
    optional_flags = [
        checkpoint.get(name, False)
        for name in (
            "include_reference_quadrature_in_observation",
            "include_arm_currents_in_observation",
            "include_capacitor_voltage_ranks_in_observation",
        )
    ]
    if any(not isinstance(flag, bool) for flag in optional_flags):
        raise ValueError("Metadados de observação inválidos")
    include_quadrature, include_arm_currents, include_ranks = optional_flags
    extra_phase_components = int(include_quadrature) + 2 * int(include_arm_currents)
    submodule_features = num_submodules * (1 + int(include_ranks))
    if include_current_reference is None:
        valid_observation_dims = {
            (2 + extra_phase_components) * num_phases + submodule_features,
            (3 + extra_phase_components) * num_phases + submodule_features,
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
        observation_components = (
            (3 if include_current_reference else 2) + extra_phase_components
        )
        expected_observation_dim = (
            observation_components * num_phases + submodule_features
        )
        if observation_dim != expected_observation_dim:
            raise ValueError(
                "Dimensão de observação incompatível com o número de fases"
            )
    return num_phases


def main():
    """Load the latest agent, simulate the validation time, and plot it."""
    model_path = find_latest_model()  # o modelo mais recente da pasta models
    # model_path = Path("../models/ppo_eal_mmc_monofasico_20261210_003751.pt")
    print(f"Modelo selecionado: {model_path}", flush=True)

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    seed = checkpoint.get("seed", SEED)
    set_random_seed(seed)
    num_phases = get_num_phases(checkpoint, Path(model_path))

    if USE_MAIN_ELECTRICAL_PARAMETERS:
        checkpoint = apply_main_electrical_parameters(checkpoint)
        print("Parâmetros elétricos carregados de main.py", flush=True)
    else:
        print("Parâmetros elétricos carregados do checkpoint", flush=True)

    env = create_validation_env(checkpoint, duration=VALIDATION_DURATION)
    actor = load_actor_from_checkpoint(checkpoint, env)
    reference = SinusoidalReference(
        REFERENCE_AMPLITUDE,
        REFERENCE_FREQUENCY,
        REFERENCE_PHASE_DEGREES,
        num_phases=num_phases,
    )
    observation, _ = env.reset(
        seed=seed,
        options={
            "current_reference": reference(0.0),
            "current_reference_quadrature": reference.quadrature(0.0),
        },
    )

    sample_times = []
    phase_outputs = []
    references = []
    costs = []
    rewards = []
    capacitor_voltage_ripples = []
    capacitor_voltages_history = []

    total_control_steps = env.episode_steps
    progress_interval = max(1, total_control_steps // 100)

    with torch.no_grad():
        for control_step in range(total_control_steps):
            if USE_DETERMINISTIC_ACTIONS:
                action_array = greedy_action(actor, observation)
            else:
                state = torch.as_tensor(
                    observation, dtype=torch.float32, device="cpu"
                )
                action, _, _ = actor.get_action_and_value(state, action=None)
                action_array = action.detach().cpu().numpy()

            sample_time = env._simulation_time
            env.set_current_reference(
                reference(sample_time),
                quadrature=reference.quadrature(sample_time),
            )
            observation, reward, terminated, truncated, info = env.step(
                action_array
            )
            sample_times.append(info["time"])
            phase_outputs.append(info["phase_outputs"])
            references.append(info["current_reference"])
            costs.append(info["costs"])
            rewards.append(float(reward))

            capacitor_voltages = env.get_measurements()["capacitor_voltages"]
            capacitor_voltages_history.append(capacitor_voltages)
            capacitor_voltage_ripples.append(
                np.max(
                    np.abs(capacitor_voltages - env.voltage_base)
                    / env.voltage_base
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
    capacitor_voltages_history = np.asarray(capacitor_voltages_history)

    load_currents = phase_outputs[:, :, 2]
    tracking_errors = references - load_currents

    rms_tracking_error = np.sqrt(np.mean(tracking_errors ** 2, axis=0))
    print(
        "Recompensa média: "
        f"{np.mean(rewards):.6f}",
        flush=True,
    )
    print(
        "RMS do erro de rastreamento: "
        f"{np.sqrt(np.mean(tracking_errors ** 2)):.6f} A",
        flush=True,
    )
    print(
        "Custo médio de ripple: "
        f"{np.mean(costs[:, 0]):.6f}",
        flush=True,
    )
    print(
        "Custo médio da corrente circulante: "
        f"{np.mean(costs[:, 1]):.6f}",
        flush=True,
    )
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
    plt.plot(sample_times, capacitor_voltages_history, linewidth=0.8)
    plt.axhline(env.voltage_base, color="k", linestyle="--", linewidth=1)
    plt.xlabel("Tempo (s)")
    plt.ylabel("Tensão (V)")
    plt.title("Tensões dos capacitores dos submódulos")
    plt.grid(True)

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
    plt.ylabel("Excesso relativo sobre o limite")
    plt.title("Custos de segurança por amostra do agente")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
