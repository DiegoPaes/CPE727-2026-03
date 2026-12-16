"""Run inference validation for configured MMC models and reference levels."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIRECTORY))

import src.MMC_equations as mmc
from main import (
    ARM_INDUCTANCE,
    ARM_RESISTANCE,
    CAPACITANCE,
    CURRENT_BASE,
    DC_LINK_VOLTAGE,
    FILTER_INDUCTANCE,
    FILTER_RESISTANCE,
    NUM_PHASES,
    REFERENCE_FREQUENCY,
    REFERENCE_PHASE_DEGREES,
    SEED,
    VALIDATION_DURATION,
    VOLTAGE_BASE,
    SinusoidalReference,
    create_validation_env,
    create_expert_controller,
    load_actor_from_checkpoint,
    set_random_seed,
)
from src.controlador_psim import (
    ControladorPSIM,
    GRAVAR_A_CADA as PSIM_RECORD_STRIDE,
    PASSO as PSIM_TIME_STEP,
)
from src.ppo_eal_training import greedy_action
from src.validation_metrics_to_markdown import convert_csv_to_markdown


# Add or remove project-relative checkpoint paths here.
MODEL_PATHS = [
    Path("models/MLP.pt"),
    Path("models/MLP+Regulação.pt"),
    Path("models/Autoencoder+Classificador.pt")
]
REFERENCE_AMPLITUDES_PU = (1.1, 0.5)
# Escolha "psim" para o controlador exportado do PSIM ou
# "environment" para o controlador clássico implementado no MMCEnv.
CLASSICAL_CONTROLLER = "environment"
VALIDATION_NUM_PHASES = 3
USE_MAIN_ELECTRICAL_PARAMETERS = True
USE_DETERMINISTIC_ACTIONS = True
STEADY_STATE_ERROR_LIMIT_PU = 0.01
CIRCULATING_CURRENT_PEAK_START_TIME_SECONDS = 0.025
THD_CYCLE_COUNT = 12
THD_MAX_HARMONIC_ORDER = 50
RESULTS_DIRECTORY = PROJECT_DIRECTORY / "results"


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
    """Determine the phase count from checkpoint metadata or its filename.

    Args:
        checkpoint: Loaded model checkpoint dictionary.
        model_path: Path to the checkpoint.

    Returns:
        Number of phases represented by the model.
    """
    if "num_phases" in checkpoint:
        return int(checkpoint["num_phases"])
    if "monofasico" in model_path.stem.lower():
        return 1
    if "trifasico" in model_path.stem.lower():
        return 3
    num_submodules = int(checkpoint["num_submodules"])
    inferred_phases, remainder = divmod(num_submodules, 2 * mmc.N)
    if remainder or inferred_phases <= 0:
        raise ValueError(f"Não foi possível inferir as fases de {model_path}")
    return inferred_phases


def calculate_current_thd(sample_times, phase_currents):
    """Calculate mean phase THD-F over the final 12 fundamental cycles.

    Args:
        sample_times: Uniform simulation sample times in seconds.
        phase_currents: Load currents with shape (time, phase), in amperes.

    Returns:
        Mean per-phase THD-F in percent, using harmonics 2 through 50.
        Returns NaN when the full window, coherent FFT bins, or a nonzero
        fundamental component are unavailable.
    """
    sample_times = np.asarray(sample_times, dtype=float)
    phase_currents = np.asarray(phase_currents, dtype=float)
    if (
        sample_times.ndim != 1
        or phase_currents.ndim != 2
        or phase_currents.shape[0] != sample_times.size
        or sample_times.size < 2
    ):
        return np.nan

    time_steps = np.diff(sample_times)
    sample_interval = float(np.mean(time_steps))
    if sample_interval <= 0 or not np.allclose(
        time_steps, sample_interval, rtol=1e-5, atol=1e-12
    ):
        return np.nan

    window_duration = THD_CYCLE_COUNT / REFERENCE_FREQUENCY
    samples_per_window = int(round(window_duration / sample_interval))
    if (
        samples_per_window <= 0
        or sample_times.size < samples_per_window
        or not np.isclose(
            samples_per_window * sample_interval,
            window_duration,
            rtol=1e-6,
            atol=1e-12,
        )
    ):
        return np.nan

    fundamental_bin = int(
        round(REFERENCE_FREQUENCY * samples_per_window * sample_interval)
    )
    harmonic_bins = fundamental_bin * np.arange(
        2, THD_MAX_HARMONIC_ORDER + 1
    )
    if (
        fundamental_bin < 1
        or not np.isclose(
            REFERENCE_FREQUENCY * samples_per_window * sample_interval,
            fundamental_bin,
            rtol=0,
            atol=1e-8,
        )
        or harmonic_bins[-1] >= samples_per_window // 2 + 1
    ):
        return np.nan

    current_window = phase_currents[-samples_per_window:]
    spectrum = np.fft.rfft(current_window, axis=0)
    fundamental_magnitude = np.abs(spectrum[fundamental_bin])
    harmonic_magnitudes = np.abs(spectrum[harmonic_bins])
    harmonic_sum = np.sqrt(np.sum(harmonic_magnitudes**2, axis=0))
    phase_thd = np.divide(
        harmonic_sum * 100,
        fundamental_magnitude,
        out=np.full_like(fundamental_magnitude, np.nan, dtype=float),
        where=fundamental_magnitude > np.finfo(float).eps,
    )
    valid_phase_thd = phase_thd[np.isfinite(phase_thd)]
    if not valid_phase_thd.size:
        return np.nan
    return float(np.mean(valid_phase_thd))


def calculate_metrics(sample_times, references, phase_outputs, ripples, current_base):
    """Calculate steady-state metrics and the requested settling time.

    Args:
        sample_times: Simulation sample times in seconds.
        references: Reference currents, with shape (time, phase).
        phase_outputs: Environment outputs, with shape (time, phase, signal).
        ripples: Maximum relative capacitor ripple at each sample.
        current_base: Current normalization base in amperes.

    Returns:
        Dictionary of steady-state metrics. Settling and ripple metrics are
        NaN if the error threshold is never reached. The circulating-current
        deviation uses samples from its configured fixed start time onward.
    """
    load_currents = phase_outputs[:, :, 2]
    tracking_errors_pu = (references - load_currents) / current_base
    settled_samples = np.flatnonzero(
        np.max(np.abs(tracking_errors_pu), axis=1)
        < STEADY_STATE_ERROR_LIMIT_PU
    )
    if settled_samples.size:
        steady_start = settled_samples[0]
        steady_ripples = ripples[steady_start:]
        ripple_mean = float(np.mean(steady_ripples))
        settling_time_ms = float(sample_times[steady_start] * 1000)
        ripple_mean_percent = ripple_mean * 100
        ripple_max_deviation_percent = float(
            np.max(np.abs(steady_ripples - ripple_mean)) * 100
        )
    else:
        settling_time_ms = np.nan
        ripple_mean_percent = np.nan
        ripple_max_deviation_percent = np.nan

    peak_window = sample_times >= CIRCULATING_CURRENT_PEAK_START_TIME_SECONDS
    if np.any(peak_window):
        filtered_current_pu = phase_outputs[peak_window, :, 7] / current_base
        filtered_mean = float(np.mean(filtered_current_pu))
        circulating_current_max_deviation_pu = float(
            np.max(np.abs(filtered_current_pu - filtered_mean))
        )
    else:
        circulating_current_max_deviation_pu = np.nan

    load_current_thd_percent = calculate_current_thd(
        sample_times,
        phase_outputs[:, :, 2],
    )
    return {
        "settling_time_ms": settling_time_ms,
        "ripple_mean_percent": ripple_mean_percent,
        "ripple_max_deviation_percent": ripple_max_deviation_percent,
        "circulating_filtered_max_deviation_pu": (
            circulating_current_max_deviation_pu
        ),
        "load_current_thd_mean_percent": load_current_thd_percent,
    }


def extract_phase_observation(observation, env, phase):
    """Extract one phase's features from a multi-phase environment state.

    Args:
        observation: Flattened environment observation.
        env: Configured multi-phase MMC environment.
        phase: Zero-based phase index to extract.

    Returns:
        Observation matching the feature layout of a single-phase actor.
    """
    phase_count = env.num_phases
    if not 0 <= phase < phase_count:
        raise ValueError("Phase index is outside the environment phase count")

    phase_features = []
    offset = 0
    feature_blocks = (
        True,
        env.include_current_reference_in_observation,
        env.include_reference_quadrature_in_observation,
        True,
        env.include_arm_currents_in_observation,
        env.include_arm_currents_in_observation,
    )
    for include_feature in feature_blocks:
        if include_feature:
            phase_features.append(np.asarray([observation[offset + phase]]))
            offset += phase_count

    cells_per_phase = 2 * env.num_submodules_per_arm
    cell_start = offset + phase * cells_per_phase
    phase_features.append(observation[cell_start : cell_start + cells_per_phase])
    offset += phase_count * cells_per_phase
    if env.include_capacitor_voltage_ranks_in_observation:
        rank_start = offset + phase * cells_per_phase
        phase_features.append(observation[rank_start : rank_start + cells_per_phase])

    return np.concatenate(phase_features).astype(np.float32, copy=False)


def get_actor_action(actor, observation, env, replicate_single_phase):
    """Get actor actions, optionally applying a single-phase actor per leg.

    Args:
        actor: Actor network loaded from a checkpoint.
        observation: Current flattened environment observation.
        env: Configured MMC environment.
        replicate_single_phase: Apply the same actor independently to each
            phase and concatenate the resulting per-leg actions.

    Returns:
        MultiDiscrete action array for the environment.
    """
    phase_observations = (
        [
            extract_phase_observation(observation, env, phase)
            for phase in range(env.num_phases)
        ]
        if replicate_single_phase
        else [observation]
    )
    actions = []
    for phase_observation in phase_observations:
        if USE_DETERMINISTIC_ACTIONS:
            action = greedy_action(actor, phase_observation)
        else:
            state = torch.as_tensor(phase_observation, dtype=torch.float32)
            sampled_action, _, _ = actor.get_action_and_value(state, action=None)
            action = sampled_action.detach().cpu().numpy()
        actions.append(np.asarray(action, dtype=np.int64).reshape(-1))
    return np.concatenate(actions)


def save_validation_plots(
    prefix,
    sample_times,
    phase_outputs,
    references,
    costs,
    ripples,
    capacitor_voltages_history,
    voltage_base,
    num_phases,
):
    """Save all figures generated by the single-model validation as PDFs.

    Args:
        prefix: Filename prefix identifying the model and amplitude.
        sample_times: Simulation sample times in seconds.
        phase_outputs: Environment outputs, with shape (time, phase, signal).
        references: Reference currents, with shape (time, phase).
        costs: Per-step safety costs.
        ripples: Maximum relative capacitor ripple at each sample.
        capacitor_voltages_history: Capacitor voltages at each sample.
        voltage_base: Nominal capacitor voltage in volts.
        num_phases: Number of phase currents in the model.
    """
    load_currents = phase_outputs[:, :, 2]
    tracking_errors = references - load_currents
    figures = []

    _, axes = plt.subplots(num_phases, 1, sharex=True, squeeze=False)
    axes = axes[:, 0]
    for phase, axis in enumerate(axes):
        axis.plot(sample_times, references[:, phase], "--", label="Referência")
        axis.plot(sample_times, load_currents[:, phase], label="Corrente medida")
        axis.set_ylabel(f"Fase {phase + 1} (A)")
        axis.grid(True)
        axis.legend()
    axes[-1].set_xlabel("Tempo (s)")
    figures.append(("tracking", plt.gcf()))
    plt.suptitle("Rastreamento das correntes por fase em inferência")

    figure = plt.figure()
    for phase in range(num_phases):
        plt.plot(sample_times, tracking_errors[:, phase], label=f"Fase {phase + 1}")
    plt.xlabel("Tempo (s)")
    plt.ylabel("Erro de rastreamento (A)")
    plt.title("Erro instantâneo entre referência e corrente de carga")
    plt.grid(True)
    plt.legend()
    figures.append(("tracking_error", figure))

    _, axes = plt.subplots(num_phases, 1, sharex=True, squeeze=False)
    axes = axes[:, 0]
    for phase, axis in enumerate(axes):
        axis.plot(sample_times, phase_outputs[:, phase, 7], label="Componente filtrada")
        axis.set_ylabel(f"Fase {phase + 1} (A)")
        axis.grid(True)
        axis.legend()
    axes[-1].set_xlabel("Tempo (s)")
    figures.append(("circulating_currents", plt.gcf()))
    plt.suptitle("Correntes circulantes por fase")

    for output_index, ylabel, title, name in (
        (0, "Tensão de saída (V)", "Tensões de saída por fase", "output_voltage"),
        (5, "Tensão do braço superior (V)", "Braços superiores por fase", "upper_arm_voltage"),
        (6, "Tensão do braço inferior (V)", "Braços inferiores por fase", "lower_arm_voltage"),
    ):
        figure = plt.figure()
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
        figures.append((name, figure))

    figure = plt.figure()
    plt.plot(sample_times, ripples, label="Ripple máximo relativo")
    plt.xlabel("Tempo (s)")
    plt.ylabel("Ripple relativo")
    plt.title("Ripple máximo nos capacitores dos submódulos")
    plt.grid(True)
    plt.legend()
    figures.append(("capacitor_ripple", figure))

    figure = plt.figure()
    plt.plot(sample_times, capacitor_voltages_history, linewidth=0.8)
    plt.axhline(voltage_base, color="k", linestyle="--", linewidth=1)
    plt.xlabel("Tempo (s)")
    plt.ylabel("Tensão (V)")
    plt.title("Tensões dos capacitores dos submódulos")
    plt.grid(True)
    figures.append(("capacitor_voltages", figure))

    figure = plt.figure()
    plt.step(sample_times, costs[:, 0], where="post", label="Ripple de tensão")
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
    figures.append(("safety_costs", figure))

    for name, figure in figures:
        figure.savefig(RESULTS_DIRECTORY / f"{prefix}_{name}.pdf", bbox_inches="tight")
        plt.close(figure)


def run_simulation(
    model_path,
    checkpoint,
    amplitude_pu,
    run_prefix,
    use_classical_controller=False,
):
    """Run an agent or classical controller and save metrics and figures.

    Args:
        model_path: Path of the loaded checkpoint, used to identify phases.
        checkpoint: Loaded model checkpoint dictionary.
        amplitude_pu: Reference peak amplitude in per-unit.
        run_prefix: Filename prefix for this model/amplitude pair.
        use_classical_controller: Use the environment's classical controller
            instead of a checkpoint actor.

    Returns:
        Dictionary containing model identification, amplitude, and metrics.
    """
    seed = checkpoint.get("seed", SEED)
    set_random_seed(seed)
    model_num_phases = get_num_phases(checkpoint, model_path)
    if model_num_phases not in (1, VALIDATION_NUM_PHASES):
        raise ValueError(
            "A validação trifásica aceita modelos monofásicos ou trifásicos"
        )

    simulation_checkpoint = checkpoint.copy()
    simulation_checkpoint["num_phases"] = VALIDATION_NUM_PHASES
    if use_classical_controller:
        if CLASSICAL_CONTROLLER not in ("psim", "environment"):
            raise ValueError(
                'CLASSICAL_CONTROLLER deve ser "psim" ou "environment"'
            )
        if CLASSICAL_CONTROLLER == "psim":
            env = create_validation_env(
                simulation_checkpoint,
                duration=VALIDATION_DURATION,
                time_step=PSIM_TIME_STEP,
                control_substeps=1,
            )
            controller = ControladorPSIM(env)
        else:
            env = create_validation_env(
                simulation_checkpoint,
                duration=VALIDATION_DURATION,
            )
            controller = create_expert_controller(env)
        actor = None
    else:
        actor_checkpoint = checkpoint.copy()
        actor_checkpoint["num_phases"] = model_num_phases
        actor_env = create_validation_env(
            actor_checkpoint, duration=VALIDATION_DURATION
        )
        actor = load_actor_from_checkpoint(actor_checkpoint, actor_env)
        if model_num_phases == VALIDATION_NUM_PHASES:
            env = actor_env
        else:
            actor_env.close()
            env = create_validation_env(
                simulation_checkpoint, duration=VALIDATION_DURATION
            )
        controller = None
    reference = SinusoidalReference(
        amplitude_pu * env.current_base,
        REFERENCE_FREQUENCY,
        REFERENCE_PHASE_DEGREES,
        num_phases=VALIDATION_NUM_PHASES,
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
    ripples = []
    capacitor_voltages_history = []
    with torch.no_grad():
        record_stride = (
            PSIM_RECORD_STRIDE
            if controller is not None
            and CLASSICAL_CONTROLLER == "psim"
            else 1
        )
        for step_index in range(env.episode_steps):
            sample_time = env._simulation_time
            if controller is not None:
                current_reference = reference(sample_time)
                env.set_current_reference(
                    current_reference,
                    quadrature=reference.quadrature(sample_time),
                )
                if CLASSICAL_CONTROLLER == "psim":
                    action_array = controller.act(
                        env.get_measurements(), current_reference, sample_time
                    )
                else:
                    action_array = controller.act(env.get_measurements())
            else:
                action_array = get_actor_action(
                    actor,
                    observation,
                    env,
                    replicate_single_phase=(model_num_phases == 1),
                )
                env.set_current_reference(
                    reference(sample_time),
                    quadrature=reference.quadrature(sample_time),
                )
            observation, _, terminated, truncated, info = env.step(action_array)
            if step_index % record_stride == record_stride - 1:
                sample_times.append(info["time"])
                phase_outputs.append(info["phase_outputs"])
                references.append(info["current_reference"])
                costs.append(info["costs"])
                capacitor_voltages = env.get_measurements()["capacitor_voltages"]
                capacitor_voltages_history.append(capacitor_voltages)
                ripples.append(
                    np.max(
                        np.abs(capacitor_voltages - env.voltage_base)
                        / env.voltage_base
                    )
                )
            if terminated or truncated:
                break

    sample_times = np.asarray(sample_times)
    phase_outputs = np.asarray(phase_outputs)
    references = np.asarray(references)
    costs = np.asarray(costs)
    ripples = np.asarray(ripples)
    capacitor_voltages_history = np.asarray(capacitor_voltages_history)
    metrics = calculate_metrics(
        sample_times,
        references,
        phase_outputs,
        ripples,
        env.current_base,
    )
    save_validation_plots(
        run_prefix,
        sample_times,
        phase_outputs,
        references,
        costs,
        ripples,
        capacitor_voltages_history,
        env.voltage_base,
        env.num_phases,
    )
    env.close()
    return {
        "model": (
            "Controlador clássico"
            if use_classical_controller
            else model_path.name
        ),
        "amplitude_pu": amplitude_pu,
        **metrics,
    }


def main(model_paths=None):
    """Run every configured model at both reference amplitudes and log results."""
    configured_model_paths = MODEL_PATHS if model_paths is None else model_paths
    if not configured_model_paths:
        raise ValueError("Configure ao menos um caminho em MODEL_PATHS")

    torch.set_num_threads(1)
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = RESULTS_DIRECTORY / f"validation_metrics_{timestamp}.csv"
    fields = [
        "model",
        "amplitude_pu",
        "settling_time_ms",
        "ripple_mean_percent",
        "ripple_max_deviation_percent",
        "circulating_filtered_max_deviation_pu",
        "load_current_thd_mean_percent",
    ]

    classical_model_path = Path(configured_model_paths[0])
    if not classical_model_path.is_absolute():
        classical_model_path = PROJECT_DIRECTORY / classical_model_path
    if not classical_model_path.is_file():
        raise FileNotFoundError(f"Modelo não encontrado: {classical_model_path}")
    classical_checkpoint = torch.load(
        classical_model_path, map_location="cpu", weights_only=False
    )
    if USE_MAIN_ELECTRICAL_PARAMETERS:
        classical_checkpoint = apply_main_electrical_parameters(classical_checkpoint)

    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=fields)
        writer.writeheader()

        for amplitude_pu in REFERENCE_AMPLITUDES_PU:
            run_prefix = (
                f"{timestamp}_classical_controller_amp_"
                f"{str(amplitude_pu).replace('.', 'p')}pu"
            )
            print(
                "Simulando Controlador clássico com referência "
                f"{amplitude_pu:.1f} p.u.",
                flush=True,
            )
            result = run_simulation(
                classical_model_path,
                classical_checkpoint,
                amplitude_pu,
                run_prefix,
                use_classical_controller=True,
            )
            writer.writerow(result)
            log_file.flush()
            print(
                "  Acomodação: "
                f"{result['settling_time_ms']:.3f} ms; ripple médio: "
                f"{result['ripple_mean_percent']:.4f}% ± "
                f"{result['ripple_max_deviation_percent']:.4f}%; "
                f"desvio máximo da corrente filtrada: "
                f"{result['circulating_filtered_max_deviation_pu']:.6f} p.u.",
                f"; THD-F médio das fases: "
                f"{result['load_current_thd_mean_percent']:.4f}%",
                flush=True,
            )

        for configured_path in configured_model_paths:
            model_path = configured_path
            if not model_path.is_absolute():
                model_path = PROJECT_DIRECTORY / model_path
            if not model_path.is_file():
                raise FileNotFoundError(f"Modelo não encontrado: {model_path}")
            if model_path == classical_model_path:
                checkpoint = classical_checkpoint.copy()
            else:
                checkpoint = torch.load(
                    model_path, map_location="cpu", weights_only=False
                )
                if USE_MAIN_ELECTRICAL_PARAMETERS:
                    checkpoint = apply_main_electrical_parameters(checkpoint)

            for amplitude_pu in REFERENCE_AMPLITUDES_PU:
                run_prefix = (
                    f"{timestamp}_{model_path.stem}_amp_{str(amplitude_pu).replace('.', 'p')}pu"
                )
                print(
                    f"Simulando {model_path.name} com referência {amplitude_pu:.1f} p.u.",
                    flush=True,
                )
                result = run_simulation(
                    model_path,
                    checkpoint,
                    amplitude_pu,
                    run_prefix,
                )
                writer.writerow(result)
                log_file.flush()
                print(
                    "  Acomodação: "
                    f"{result['settling_time_ms']:.3f} ms; ripple médio: "
                    f"{result['ripple_mean_percent']:.4f}% ± "
                    f"{result['ripple_max_deviation_percent']:.4f}%; "
                    f"desvio máximo da corrente filtrada: "
                    f"{result['circulating_filtered_max_deviation_pu']:.6f} p.u.",
                    f"; THD-F médio das fases: "
                    f"{result['load_current_thd_mean_percent']:.4f}%",
                    flush=True,
                )

    markdown_path = convert_csv_to_markdown(log_path)
    print(f"Métricas registradas em {log_path}", flush=True)
    print(f"Tabela Markdown registrada em {markdown_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_paths",
        nargs="*",
        type=Path,
        help="Checkpoint paths; defaults to MODEL_PATHS when omitted.",
    )
    arguments = parser.parse_args()
    main(arguments.model_paths or None)