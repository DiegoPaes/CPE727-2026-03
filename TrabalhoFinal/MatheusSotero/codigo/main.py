"""Train and validate PPO-EAL control for the configurable-phase MMC.

Pipeline executed by ``python main.py``:

1. Training environment with the same plant as the PSIM model and one agent
   decision every 50 us. The solver integrates each decision with a single
   RK4 step of 50 us: the switching states only change at the decision
   instants, and this gives the same waveforms as 50 steps of 1 us, about
   17 times faster.
2. Imitation pretraining (``src/ppo_eal_training.py``): the actor imitates
   the classical controller ``ClassicalMMCController`` of ``src/MMCEnv.py``
   (current control, energy and circulating-current control, NLM, and
   capacitor-voltage sorting) through behavior cloning followed by DAgger.
3. PPO-EAL fine-tuning of the imitated actor with the capacitor-voltage
   ripple and second-harmonic circulating-current constraints. The
   fine-tuning runs until the total time reaches ``TRAINING_TIME_BUDGET_HOURS``
   (or ``TRAINING_EPISODES`` iterations, whichever comes first).
4. Deterministic evaluations during the fine-tuning keep the best actor:
   cases starting at nominal capacitor voltages and cases starting with
   imbalanced capacitors, compared with the classical controller. The best
   actor is saved in ``models/`` and validated for 0.6 s, the PSIM
   simulation time.
"""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import copy
from datetime import datetime
from pathlib import Path
import random
import re
import sys
import traceback
from time import monotonic

import numpy as np
import torch
from torch import nn

from src.MMCEnv import ClassicalMMCController, MMCEnv
from src.ppo_eal_networks import (
    AutoencoderActor,
    AutoencoderActorBackbone,
    FlexibleActor,
    MLPActorBackbone,
    UnifiedCritics,
    set_observation_statistics,
)
from src.ppo_eal_training import (
    PPOEALTrainer,
    evaluate_policy,
    format_duration,
    greedy_action,
    observation_metadata,
    run_imitation_pretraining,
)


PROJECT_DIRECTORY = Path(__file__).resolve().parent
SEED = 42
# Redes pequenas avaliadas uma observacao por vez (coleta e avaliacao) rodam
# mais rapido com uma unica thread do PyTorch; os lotes de treino usam todas.
TORCH_NUM_THREADS = 1
TORCH_TRAINING_THREADS = torch.get_num_threads()

# Parametros eletricos do MMC (iguais aos da planta do PSIM)
NUM_PHASES = 1
NUM_SUBMODULES_PER_ARM = 10
DC_LINK_VOLTAGE = 8e3
CAPACITANCE = 1e-2
ARM_RESISTANCE = 0.01
ARM_INDUCTANCE = 5e-3
FILTER_RESISTANCE = 20.0
FILTER_INDUCTANCE = FILTER_RESISTANCE * 1e-3
CURRENT_BASE = 100 #325.0
VOLTAGE_BASE = DC_LINK_VOLTAGE / NUM_SUBMODULES_PER_ARM

# Referencias de corrente em amperes
REFERENCE_AMPLITUDE = 100.0 # usado apenas na validação, durante o treinamento a referencia é randomizada
REFERENCE_FREQUENCY = 60.0  #usado apenas na validação, durante o treinamento a referencia é randomizada
REFERENCE_PHASE_DEGREES = 90.0

# Treino: amplitude e fase sorteadas a cada episodio, para o agente aprender a
# faixa de operacao inteira e nao uma unica trajetoria.
REFERENCE_AMPLITUDE_RANGE = (50.0, 110.0)
REFERENCE_FREQUENCY_RANGE = (59.99, 60.01)
REFERENCE_PHASE_RANGE = (0.0, 2 * np.pi)

# Configuracao da simulacao e seguranca
# Duracao do treino: o ajuste fino PPO-EAL para quando o tempo total
# (imitacao + PPO) chega a TRAINING_TIME_BUDGET_HOURS ou quando completa
# TRAINING_EPISODES iteracoes, o que vier primeiro. Com None, vale so o
# numero de iteracoes.
TRAINING_TIME_BUDGET_HOURS = 4.5

# Limite de iteracoes PPO-EAL (cada uma = 1 episodio de 0,2 s)
TRAINING_EPISODES = 1500

# Tempo reservado no fim para salvar os modelos e rodar as validacoes
FINAL_STAGE_RESERVE_SECONDS = 120.0

# Um passo RK4 por decisao (validado contra 50 passos de 1 us)
SIMULATION_TIME_STEP = 50e-6
CONTROL_SUBSTEPS = 1
VALIDATION_DURATION = 0.6  # mesmo tempo de simulacao do PSIM
ENABLE_VOLTAGE_RIPPLE_COST = True
ENABLE_CIRCULATING_CURRENT_COST = True
ENABLE_LOAD_PRE_TRAINED_LAMBDAS = False
INCLUDE_CURRENT_REFERENCE_IN_OBSERVATION = True
WEIGHT_DECAY = 1E-3  # regularizacao L2 para evitar saturacao do ator

# Observacao ampliada: quadratura da referencia, correntes de braco e posicao
# (rank) de cada capacitor no seu braco, que e o que um sorting usa.
INCLUDE_REFERENCE_QUADRATURE_IN_OBSERVATION = True
INCLUDE_ARM_CURRENTS_IN_OBSERVATION = True
INCLUDE_CAPACITOR_VOLTAGE_RANKS_IN_OBSERVATION = True
CAPACITOR_VOLTAGE_DEVIATION_SCALE = 10.0  # observa (v_C/V_base - 1)*10

# Padroniza as entradas das redes com estatisticas dos dados do especialista
NORMALIZE_OBSERVATIONS = True

# Habilita ou desabilita o autoencoder no ator
AUTOENCODER_SETTINGS = {
    "enabled": True,
    "latent_dim": 32,
}
CLASSIFIER_SETTINGS = {
    "depth": 1,
    "width": 128,
}

# Estado inicial sorteado: desvio individual e desvio comum por braco.
INITIAL_CAPACITOR_VOLTAGE_SPREAD = 0.03
INITIAL_ARM_VOLTAGE_OFFSET = 0.05
VOLTAGE_RIPPLE_LIMIT = 0.04
CIRCULATING_CURRENT_LIMIT_PU = 0.04
PRETRAINED_MODEL_PATH = None  # com a observacao nova, os modelos antigos nao servem
# PRETRAINED_MODEL_PATH = (
#     PROJECT_DIRECTORY
#     / "models"
#     / "ppo_eal_mmc_monofasico_AAAAMMDD_HHMMSS_imitacao.pt"
# )

# Pre-treino por imitacao do controlador classico (ignorado quando
# PRETRAINED_MODEL_PATH e informado)
RUN_IMITATION_PRETRAINING = True
EXPERT_CONTROLLER_GAINS = {
    "current_gain": 0.5,
    "circulating_gain": 0.5,
    "energy_gain": 150.0,
    "balance_gain": 300.0,
}
IMITATION_SETTINGS = {
    "expert_episodes": 30,
    "dagger_iterations": 4,
    "dagger_episodes": 10,
    "dagger_expert_probability": 0.5,
    "epochs": 40,
    "dagger_epochs": 20,
    "batch_size": 1024,
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "label_smoothing": 0.02,
    "validation_fraction": 0.1,
    "normalizer_min_std": 1e-3,
    "training_threads": TORCH_TRAINING_THREADS,
}

# Hiperparametros do modelo PPO-EAL (ajuste fino a partir do ator imitado)
PPO_HYPERPARAMETERS = {
    "actor_depth": 5,
    "actor_width": 256,
    "actor_learning_rate": 1e-5,
    "weight_decay": WEIGHT_DECAY,
    "actor_activation": nn.ReLU,
    "critic_depth": 3,
    "critic_width": 256,
    "critic_learning_rate": 3e-4,
    "critic_activation": nn.ReLU,
    "lambda_initial_value": 1.0,
    "lambda_learning_rate": 1e-2,
    "lambda_momentum": 0.05,
    "cost_tolerances": (0.01, 0.01), # excesso relativo medio tolerado por rollout (ripple e corrente circulante)
    "beta_penalty": 1.0,
    "gamma": 0.995,  # horizonte efetivo de ~200 decisoes (10 ms)
    "gae_lambda": 0.97,
    "ppo_clip_epsilon": 0.2,
    "advantage_norm_epsilon": 1e-8,
    "entropy_coefficient": 1e-4,
    "target_kl": 0.01,
    "rollout_steps": 4000,  # 0,2 s de simulacao por iteracao
    "ppo_epochs": 10,
    "minibatch_size": 1000,
    "critic_warmup_iterations": 10,  # so os criticos aprendem nas primeiras iteracoes
    "cost_advantage_std_floor": 0.05,
    "zero_cost_advantages_without_violation": True,
    "rollout_num_threads": TORCH_NUM_THREADS,
    "update_num_threads": TORCH_TRAINING_THREADS,
}
CHECKPOINT_INTERVAL = 100  # cada checkpoint ocupa cerca de 9 MB
LOG_INTERVAL = 10
EARLY_STOPPING_REWARD_THRESHOLD = -2e-4
EARLY_STOPPING_COST_THRESHOLD = 1e-4
TRAINING_PROFILES = {
    "model1": {
        "weight_decay": 0.0,
        "autoencoder_enabled": False,
        "early_stopping_reward_threshold": None,
        "early_stopping_cost_threshold": None,
    },
    "model2": {
        "weight_decay": 1e-3,
        "autoencoder_enabled": False,
        "early_stopping_reward_threshold": 2e-4,
        "early_stopping_cost_threshold": 1e-4,
    },
    "model3": {
        "weight_decay": 1e-3,
        "autoencoder_enabled": True,
        "early_stopping_reward_threshold": 2e-4,
        "early_stopping_cost_threshold": 1e-4,
    },
}
ROLLOUT_LOG_INTERVAL = 0
MINIBATCH_LOG_INTERVAL = 0
# Avaliacao deterministica periodica com os capacitores partindo de 800 V
# (amplitude em A, fase em graus)
EVALUATION_INTERVAL = 20
EVALUATION_DURATION = 0.2
EVALUATION_REFERENCES = ((100.0, 0.0), (70.0, 230.0))
# Casos de recuperacao (amplitude em A, fase em graus, semente do estado
# inicial sorteado): a semente 1044 comeca com cerca de 8 % de diferenca
# entre os bracos e a 1058 com a energia total 3,7 % abaixo da nominal
EVALUATION_RECOVERY_CASES = ((55.0, 120.0, 1044), (90.0, 300.0, 1058))
# Na recuperacao, o custo C1 medio pode passar o do controlador classico em
# no maximo esta fracao
EVALUATION_RECOVERY_C1_MARGIN = 0.05


def set_random_seed(seed):
    """Seed Python, NumPy, and PyTorch random number generators.

    Args:
        seed: Integer seed used for reproducible random-number generation.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def enabled_costs():
    """Return the active constraint-cost switches in PPO-EAL cost order."""
    return (
        ENABLE_VOLTAGE_RIPPLE_COST,
        ENABLE_CIRCULATING_CURRENT_COST,
    )


def create_mmc_env(
    episode_duration=0.1,
    time_step=SIMULATION_TIME_STEP,
    control_substeps=CONTROL_SUBSTEPS,
    num_phases=NUM_PHASES,
    num_submodules_per_arm=NUM_SUBMODULES_PER_ARM,
    dc_link_voltage=DC_LINK_VOLTAGE,
    capacitance=CAPACITANCE,
    arm_resistance=ARM_RESISTANCE,
    arm_inductance=ARM_INDUCTANCE,
    filter_resistance=FILTER_RESISTANCE,
    filter_inductance=FILTER_INDUCTANCE,
    current_base=CURRENT_BASE,
    voltage_base=VOLTAGE_BASE,
    include_current_reference_in_observation=(
        INCLUDE_CURRENT_REFERENCE_IN_OBSERVATION
    ),
    voltage_ripple_limit=VOLTAGE_RIPPLE_LIMIT,
    circulating_current_limit_pu=CIRCULATING_CURRENT_LIMIT_PU,
    include_reference_quadrature_in_observation=(
        INCLUDE_REFERENCE_QUADRATURE_IN_OBSERVATION
    ),
    include_arm_currents_in_observation=INCLUDE_ARM_CURRENTS_IN_OBSERVATION,
    include_capacitor_voltage_ranks_in_observation=(
        INCLUDE_CAPACITOR_VOLTAGE_RANKS_IN_OBSERVATION
    ),
    capacitor_voltage_deviation_scale=CAPACITOR_VOLTAGE_DEVIATION_SCALE,
    initial_capacitor_voltage_spread=0.0,
    initial_arm_voltage_offset=0.0,
):
    """Create an MMC environment using the configured physical limits.

    Args:
        episode_duration: Maximum simulated time per episode in seconds.
        time_step: Solver integration period in seconds.
        control_substeps: Solver steps held for each agent decision.
        num_phases: Number of converter legs.
        num_submodules_per_arm: Full-Bridge submodules in each arm.
        dc_link_voltage: DC-link voltage in volts.
        capacitance: Submodule capacitance in farads.
        arm_resistance: Arm resistance in ohms.
        arm_inductance: Arm inductance in henries.
        filter_resistance: AC-side (load) resistance in ohms.
        filter_inductance: AC-side (load) inductance in henries.
        current_base: Current base used by the observation and the reward.
        voltage_base: Capacitor-voltage base in volts.
        include_current_reference_in_observation: Whether the observation
            carries the current reference.
        voltage_ripple_limit: Allowed relative capacitor-voltage deviation.
        circulating_current_limit_pu: Allowed second-harmonic circulating
            current in per unit of ``current_base``.
        include_reference_quadrature_in_observation: Whether the observation
            carries the reference shifted by +90 degrees.
        include_arm_currents_in_observation: Whether the observation carries
            the upper and lower arm currents.
        include_capacitor_voltage_ranks_in_observation: Whether the
            observation carries the rank of each capacitor inside its arm.
        capacitor_voltage_deviation_scale: Gain applied to
            ``v_C / voltage_base - 1``, or ``None`` for ``v_C / voltage_base``.
        initial_capacitor_voltage_spread: Relative per-submodule spread of
            the initial capacitor voltages.
        initial_arm_voltage_offset: Relative per-arm offset of the initial
            capacitor voltages.

    Returns:
        Configured ``MMCEnv`` instance.
    """
    return MMCEnv(
        episode_duration=episode_duration,
        time_step=time_step,
        control_substeps=control_substeps,
        num_phases=num_phases,
        num_submodules_per_arm=num_submodules_per_arm,
        dc_link_voltage=dc_link_voltage,
        capacitance=capacitance,
        arm_resistance=arm_resistance,
        arm_inductance=arm_inductance,
        filter_resistance=filter_resistance,
        filter_inductance=filter_inductance,
        current_base=current_base,
        voltage_base=voltage_base,
        include_current_reference_in_observation=(
            include_current_reference_in_observation
        ),
        voltage_ripple_limit=voltage_ripple_limit,
        circulating_current_limit_pu=circulating_current_limit_pu,
        include_reference_quadrature_in_observation=(
            include_reference_quadrature_in_observation
        ),
        include_arm_currents_in_observation=include_arm_currents_in_observation,
        include_capacitor_voltage_ranks_in_observation=(
            include_capacitor_voltage_ranks_in_observation
        ),
        capacitor_voltage_deviation_scale=capacitor_voltage_deviation_scale,
        initial_capacitor_voltage_spread=initial_capacitor_voltage_spread,
        initial_arm_voltage_offset=initial_arm_voltage_offset,
    )


def create_training_env():
    """Create an MMC environment with one physical episode per PPO rollout.

    Each episode starts from randomized capacitor voltages, so the agent also
    learns to recover the balance and the stored energy.

    Returns:
        ``MMCEnv`` whose episode lasts exactly one PPO rollout.
    """
    control_interval = SIMULATION_TIME_STEP * CONTROL_SUBSTEPS
    episode_duration = (
        PPO_HYPERPARAMETERS["rollout_steps"] * control_interval
    )
    return create_mmc_env(
        episode_duration=episode_duration,
        time_step=SIMULATION_TIME_STEP,
        control_substeps=CONTROL_SUBSTEPS,
        num_phases=NUM_PHASES,
        initial_capacitor_voltage_spread=INITIAL_CAPACITOR_VOLTAGE_SPREAD,
        initial_arm_voltage_offset=INITIAL_ARM_VOLTAGE_OFFSET,
    )


def balanced_phase_reference(time, num_phases=NUM_PHASES):
    """Generate balanced sinusoidal current references for all phases.

    Args:
        time: Simulation time in seconds.
        num_phases: Number of phase currents to generate.

    Returns:
        Instantaneous phase currents in amperes, ordered by phase index.
    """
    angular_frequency = 2 * np.pi * REFERENCE_FREQUENCY
    phase_angles = -2 * np.pi * np.arange(num_phases) / num_phases
    return REFERENCE_AMPLITUDE * np.sin(
        angular_frequency * time
        + np.deg2rad(REFERENCE_PHASE_DEGREES)
        + phase_angles
    )


class SinusoidalReference:
    """Balanced sinusoidal phase-current reference with fixed parameters."""

    def __init__(self, amplitude, frequency, phase_degrees, num_phases=NUM_PHASES):
        """Store the reference parameters.

        Args:
            amplitude: Peak current in amperes.
            frequency: Frequency in hertz.
            phase_degrees: Phase of the first phase in degrees.
            num_phases: Number of phase currents.
        """
        self.amplitude = float(amplitude)
        self.frequency = float(frequency)
        self.phase = float(np.deg2rad(phase_degrees))
        self.num_phases = int(num_phases)

    def _angles(self, time):
        """Return the instantaneous angle of every phase.

        Args:
            time: Simulation time in seconds.

        Returns:
            Array with one angle in radians per phase.
        """
        return (
            2 * np.pi * self.frequency * time
            + self.phase
            - 2 * np.pi * np.arange(self.num_phases) / self.num_phases
        )

    def __call__(self, time):
        """Return the instantaneous phase references.

        Args:
            time: Simulation time in seconds.

        Returns:
            Array with one current reference in amperes per phase.
        """
        return self.amplitude * np.sin(self._angles(time))

    def quadrature(self, time):
        """Return the references shifted by +90 degrees.

        Args:
            time: Simulation time in seconds.

        Returns:
            Array with one quadrature reference in amperes per phase.
        """
        return self.amplitude * np.cos(self._angles(time))


class RandomizedPhaseReference:
    """Generate balanced phase currents with parameters sampled per episode."""

    def __init__(
        self,
        num_phases,
        amplitude_range,
        frequency_range,
        phase_range,
        random_generator=None,
    ):
        """Configure the uniform sampling ranges for reference parameters.

        Args:
            num_phases: Number of phase currents to generate.
            amplitude_range: Inclusive lower and exclusive upper amplitude bounds.
            frequency_range: Positive frequency bounds sampled uniformly in
                ``log10(frequency)``.
            phase_range: Inclusive lower and exclusive upper phase bounds in radians.
            random_generator: Optional NumPy random generator.
        """
        self.num_phases = num_phases
        self.amplitude_range = self._validated_range(
            amplitude_range, "amplitude_range"
        )
        self.frequency_range = self._validated_range(
            frequency_range, "frequency_range"
        )
        if self.frequency_range[0] <= 0:
            raise ValueError("frequency_range bounds must be positive")
        self.phase_range = self._validated_range(phase_range, "phase_range")
        self.random_generator = (
            np.random.default_rng()
            if random_generator is None
            else random_generator
        )
        self.amplitude = None
        self.frequency = None
        self.phase = None

    @staticmethod
    def _validated_range(value, name):
        """Return a validated finite lower/upper pair for uniform sampling."""
        bounds = np.asarray(value, dtype=float)
        if (
            bounds.shape != (2,)
            or not np.all(np.isfinite(bounds))
            or bounds[0] > bounds[1]
        ):
            raise ValueError(f"{name} must contain finite ordered bounds")
        return tuple(bounds)

    def reset_episode(self):
        """Sample and return the amplitude, frequency, and phase for an episode."""
        self.amplitude = self.random_generator.uniform(*self.amplitude_range)
        log_frequency = self.random_generator.uniform(
            np.log10(self.frequency_range[0]),
            np.log10(self.frequency_range[1]),
        )
        self.frequency = 10.0 ** log_frequency
        self.phase = self.random_generator.uniform(*self.phase_range)
        return {
            "amplitude": self.amplitude,
            "frequency": self.frequency,
            "phase": self.phase,
        }

    def _angles(self, time):
        """Return the instantaneous angle of every phase.

        Args:
            time: Simulation time in seconds.

        Returns:
            Array with one angle in radians per phase.

        Raises:
            RuntimeError: If no episode parameters were sampled yet.
        """
        if self.amplitude is None:
            raise RuntimeError("Call reset_episode() before generating a reference")
        angular_frequency = 2 * np.pi * self.frequency
        phase_offsets = -2 * np.pi * np.arange(self.num_phases) / self.num_phases
        return angular_frequency * time + self.phase + phase_offsets

    def __call__(self, time):
        """Return instantaneous phase references for the active episode.

        Args:
            time: Simulation time in seconds.

        Returns:
            Array with one current reference in amperes per phase.
        """
        return self.amplitude * np.sin(self._angles(time))

    def quadrature(self, time):
        """Return the references shifted by +90 degrees for the active episode.

        Args:
            time: Simulation time in seconds.

        Returns:
            Array with one quadrature reference in amperes per phase.
        """
        return self.amplitude * np.cos(self._angles(time))


def build_actor(
    observation_dim,
    num_submodules,
    hyperparameters,
    normalize,
    autoencoder_settings=None,
    classifier_settings=None,
):
    """Create the PPO-EAL actor.

    Args:
        observation_dim: Number of observation features.
        num_submodules: Number of controlled submodules.
        hyperparameters: Dictionary with the actor depth, width, activation.
        normalize: Whether the backbone standardizes its inputs.
        autoencoder_settings: Optional dictionary with ``enabled`` and
            ``latent_dim``; defaults to ``AUTOENCODER_SETTINGS``.
        classifier_settings: Optional dictionary with classifier ``depth``
            and ``width``; defaults to ``CLASSIFIER_SETTINGS``.

    Returns:
        ``FlexibleActor`` or ``AutoencoderActor`` instance.
    """
    if autoencoder_settings is None:
        autoencoder_settings = AUTOENCODER_SETTINGS
    if classifier_settings is None:
        classifier_settings = CLASSIFIER_SETTINGS
    if not isinstance(autoencoder_settings.get("enabled"), bool):
        raise ValueError("autoencoder enabled setting must be a boolean")
    if autoencoder_settings["enabled"]:
        encoder_widths = [hyperparameters["actor_width"]] * hyperparameters[
            "actor_depth"
        ]
        backbone = AutoencoderActorBackbone(
            observation_dim,
            hidden_dims=encoder_widths,
            latent_dim=autoencoder_settings["latent_dim"],
            activation_fn=hyperparameters["actor_activation"],
            normalize_observations=normalize,
        )
        return AutoencoderActor(
            num_submodules,
            backbone,
            classifier_depth=classifier_settings["depth"],
            classifier_width=classifier_settings["width"],
            activation_fn=hyperparameters["actor_activation"],
        )
    return FlexibleActor(
        num_submodules,
        MLPActorBackbone(
            observation_dim,
            hidden_dims=[hyperparameters["actor_width"]]
            * hyperparameters["actor_depth"],
            activation_fn=hyperparameters["actor_activation"],
            normalize_observations=normalize,
        ),
    )


def actor_architecture_metadata(actor):
    """Describe the actor architecture for reconstructing saved checkpoints.

    Args:
        actor: Policy network created by ``build_actor``.

    Returns:
        Dictionary with the autoencoder flag and relevant latent/classifier
        dimensions, or the disabled flag for a standard actor.
    """
    if not isinstance(actor, AutoencoderActor):
        return {"autoencoder_enabled": False}
    return {
        "autoencoder_enabled": True,
        "latent_dim": actor.backbone.latent_dim,
        "classifier_depth": actor.classifier_depth,
        "classifier_width": actor.classifier_width,
    }


def build_critics(observation_dim, hyperparameters, normalize):
    """Create the reward, ripple-cost, and circulating-cost critics.

    Args:
        observation_dim: Number of observation features.
        hyperparameters: Dictionary with the critic depth, width, activation.
        normalize: Whether the critics standardize their inputs.

    Returns:
        ``UnifiedCritics`` instance.
    """
    return UnifiedCritics(
        observation_dim,
        hidden_dims=[hyperparameters["critic_width"]]
        * hyperparameters["critic_depth"],
        activation_fn=hyperparameters["critic_activation"],
        normalize_observations=normalize,
    )


def create_expert_controller(env):
    """Create the classical controller used as imitation expert.

    Args:
        env: Environment whose plant parameters the controller uses.

    Returns:
        ``ClassicalMMCController`` instance.
    """
    return ClassicalMMCController.from_env(
        env,
        reference_frequency=REFERENCE_FREQUENCY,
        **EXPERT_CONTROLLER_GAINS,
    )


def run_evaluation_cases(policy, duration=EVALUATION_DURATION):
    """Run the nominal and the recovery evaluation cases for a policy.

    Args:
        policy: Callable ``policy(observation, env)`` returning an action.
        duration: Simulated time of each case in seconds.

    Returns:
        Tuple ``(nominal_results, recovery_results)`` with the dictionaries
        returned by ``evaluate_policy``.
    """
    nominal_env = create_mmc_env(episode_duration=duration)
    nominal_results = [
        evaluate_policy(
            nominal_env,
            SinusoidalReference(amplitude, REFERENCE_FREQUENCY, phase_degrees),
            policy,
        )
        for amplitude, phase_degrees in EVALUATION_REFERENCES
    ]
    recovery_env = create_mmc_env(
        episode_duration=duration,
        initial_capacitor_voltage_spread=INITIAL_CAPACITOR_VOLTAGE_SPREAD,
        initial_arm_voltage_offset=INITIAL_ARM_VOLTAGE_OFFSET,
    )
    recovery_results = [
        evaluate_policy(
            recovery_env,
            SinusoidalReference(amplitude, REFERENCE_FREQUENCY, phase_degrees),
            policy,
            seed=seed,
        )
        for amplitude, phase_degrees, seed in EVALUATION_RECOVERY_CASES
    ]
    return nominal_results, recovery_results


def summarize_evaluation(nominal_results, recovery_results, recovery_baseline=None):
    """Combine the evaluation cases into metrics and a selection score.

    An actor is feasible when the mean costs of the nominal cases are within
    the PPO-EAL tolerances, the mean circulating-current cost of the recovery
    cases is within its tolerance, and, when a baseline is given, the mean
    ripple cost of the recovery cases exceeds the baseline by at most
    ``EVALUATION_RECOVERY_C1_MARGIN``. The initial imbalance makes the ripple
    cost of the recovery cases positive for any controller, so it is compared
    with the classical controller instead of the tolerance.

    Args:
        nominal_results: Results of the cases starting at nominal voltages.
        recovery_results: Results of the cases starting with imbalanced
            capacitor voltages (may be empty).
        recovery_baseline: Optional ``(cost_1, cost_2)`` of the classical
            controller in the recovery cases.

    Returns:
        Dictionary with the mean steady-state RMS error of all cases, the
        largest capacitor deviation of the nominal cases, the mean costs of
        each group, a feasibility flag, and a sortable score (lower is better:
        feasible actors first, then smaller error).
    """
    all_results = list(nominal_results) + list(recovery_results)
    rms_error = float(
        np.mean([result["steady_rms_tracking_error"] for result in all_results])
    )
    deviation = float(
        max(result["max_voltage_deviation"] for result in nominal_results)
    )
    cost_1 = float(np.mean([result["mean_cost_1"] for result in nominal_results]))
    cost_2 = float(np.mean([result["mean_cost_2"] for result in nominal_results]))
    recovery_cost_1 = 0.0
    recovery_cost_2 = 0.0
    if recovery_results:
        recovery_cost_1 = float(
            np.mean([result["mean_cost_1"] for result in recovery_results])
        )
        recovery_cost_2 = float(
            np.mean([result["mean_cost_2"] for result in recovery_results])
        )
    tolerance_1, tolerance_2 = PPO_HYPERPARAMETERS["cost_tolerances"]
    excess = (
        max(0.0, cost_1 - tolerance_1)
        + max(0.0, cost_2 - tolerance_2)
        + max(0.0, recovery_cost_2 - tolerance_2)
    )
    if recovery_baseline is not None and recovery_results:
        ripple_limit = (1.0 + EVALUATION_RECOVERY_C1_MARGIN) * recovery_baseline[0]
        excess += max(0.0, recovery_cost_1 - ripple_limit)
    feasible = excess == 0.0
    return {
        "rms_tracking_error": rms_error,
        "max_voltage_deviation": deviation,
        "mean_cost_1": cost_1,
        "mean_cost_2": cost_2,
        "recovery_cost_1": recovery_cost_1,
        "recovery_cost_2": recovery_cost_2,
        "feasible": feasible,
        "score": (0 if feasible else 1, rms_error + 100.0 * excess),
    }


def evaluate_actor(actor, duration=EVALUATION_DURATION, recovery_baseline=None):
    """Evaluate the greedy actor on the evaluation cases and score it.

    Args:
        actor: Actor to evaluate.
        duration: Simulated time of each evaluation case in seconds.
        recovery_baseline: Optional ``(cost_1, cost_2)`` of the classical
            controller in the recovery cases.

    Returns:
        Dictionary returned by ``summarize_evaluation``.
    """
    device = next(actor.parameters()).device
    nominal_results, recovery_results = run_evaluation_cases(
        lambda observation, _env: greedy_action(actor, observation, device),
        duration,
    )
    return summarize_evaluation(nominal_results, recovery_results, recovery_baseline)


def evaluate_expert(expert, duration=EVALUATION_DURATION):
    """Evaluate the classical controller on the evaluation cases.

    Args:
        expert: ``ClassicalMMCController`` built for the training plant.
        duration: Simulated time of each evaluation case in seconds.

    Returns:
        Dictionary returned by ``summarize_evaluation``; its recovery costs
        are the baseline used to select actors.
    """
    nominal_results, recovery_results = run_evaluation_cases(
        lambda _observation, env: expert.act(env.get_measurements()), duration
    )
    return summarize_evaluation(nominal_results, recovery_results)


def format_evaluation(evaluation, include_verdict=True):
    """Return a one-line Portuguese summary of an evaluation.

    Args:
        evaluation: Dictionary returned by ``summarize_evaluation``.
        include_verdict: Whether to state if the constraints were met.

    Returns:
        Text with the mean RMS error, the largest capacitor deviation, the
        mean costs, and, optionally, whether the constraints were met.
    """
    text = (
        f"erro RMS médio {evaluation['rms_tracking_error']:.3f} A | "
        "desvio máximo dos capacitores "
        f"{100 * evaluation['max_voltage_deviation']:.2f} % | "
        f"custos [{evaluation['mean_cost_1']:.4f}, {evaluation['mean_cost_2']:.4f}]"
    )
    if EVALUATION_RECOVERY_CASES and "recovery_cost_1" in evaluation:
        text += (
            " | custos na recuperação "
            f"[{evaluation['recovery_cost_1']:.4f}, "
            f"{evaluation['recovery_cost_2']:.4f}]"
        )
    if include_verdict:
        text += f" | {'dentro' if evaluation['feasible'] else 'fora'} das restrições"
    return text


class BestActorTracker:
    """Keep the weights of the best actor found by periodic evaluations."""

    def __init__(self):
        """Start without any evaluated actor."""
        self.score = None
        self.iteration = None
        self.evaluation = None
        self.actor_state = None
        self.critics_state = None

    def consider(self, actor, critics, iteration, evaluation):
        """Store the networks when the evaluation beats the current best.

        Args:
            actor: Actor that was evaluated.
            critics: Critics trained together with the actor.
            iteration: PPO iteration of the evaluation (0 before PPO).
            evaluation: Dictionary returned by ``evaluate_actor``.

        Returns:
            True when the actor became the new best.
        """
        if self.score is not None and evaluation["score"] >= self.score:
            return False
        self.score = evaluation["score"]
        self.iteration = iteration
        self.evaluation = evaluation
        self.actor_state = copy.deepcopy(actor.state_dict())
        self.critics_state = copy.deepcopy(critics.state_dict())
        return True


def model_path_for(num_phases, suffix=""):
    """Return a timestamped path inside ``models`` and its timestamp.

    Args:
        num_phases: Number of phases, used in the file name.
        suffix: Optional text appended to the file name.

    Returns:
        Tuple ``(path, timestamp)``.
    """
    models_directory = PROJECT_DIRECTORY / "models"
    models_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    phase_label = {
        1: "monofasico",
        3: "trifasico",
    }.get(num_phases, f"{num_phases}fases")
    file_name = f"ppo_eal_mmc_{phase_label}_{timestamp}{suffix}.pt"
    return models_directory / file_name, timestamp


def model_metadata(env, actor):
    """Return the configuration saved next to the network weights.

    Args:
        env: Environment used in training.
        actor: Trained actor, used to record whether it normalizes inputs.

    Returns:
        Dictionary with the plant, reference, and observation settings.
    """
    return {
        "seed": SEED,
        "reference_amplitude": REFERENCE_AMPLITUDE,
        "reference_frequency": REFERENCE_FREQUENCY,
        "reference_phase_degrees": REFERENCE_PHASE_DEGREES,
        "reference_amplitude_range": REFERENCE_AMPLITUDE_RANGE,
        "reference_frequency_range": REFERENCE_FREQUENCY_RANGE,
        "reference_phase_range": REFERENCE_PHASE_RANGE,
        "num_phases": env.num_phases,
        "num_submodules_per_arm": NUM_SUBMODULES_PER_ARM,
        "dc_link_voltage": DC_LINK_VOLTAGE,
        "capacitance": CAPACITANCE,
        "arm_resistance": ARM_RESISTANCE,
        "arm_inductance": ARM_INDUCTANCE,
        "filter_resistance": FILTER_RESISTANCE,
        "filter_inductance": FILTER_INDUCTANCE,
        "current_base": CURRENT_BASE,
        "voltage_base": VOLTAGE_BASE,
        "simulation_time_step": SIMULATION_TIME_STEP,
        "control_substeps": CONTROL_SUBSTEPS,
        "include_current_reference_in_observation": (
            env.include_current_reference_in_observation
        ),
        **observation_metadata(env, actor),
        "actor_architecture": actor_architecture_metadata(actor),
        "voltage_ripple_limit": VOLTAGE_RIPPLE_LIMIT,
        "circulating_current_limit_pu": CIRCULATING_CURRENT_LIMIT_PU,
        "observation_dim": env.observation_space.shape[0],
        "num_submodules": env.action_space.nvec.size,
    }


def save_trained_network(trainer, completed_iterations, suffix="", extra=None):
    """Save the trained actor, critics, and training configuration.

    Args:
        trainer: PPO-EAL trainer containing the trained networks.
        completed_iterations: Number of PPO training iterations completed.
        suffix: Optional text appended to the file name.
        extra: Optional dictionary merged into the saved checkpoint.

    Returns:
        Path to the phase-tagged timestamped model file.
    """
    model_path, timestamp = model_path_for(trainer.env.num_phases, suffix)
    checkpoint = {
        "timestamp": timestamp,
        "episode": completed_iterations,
        "actor": trainer.actor.state_dict(),
        "critics": trainer.critics.state_dict(),
        "ppo_hyperparameters": trainer.hyperparameters,
        "actor_optimizer": trainer.actor_optimizer.state_dict(),
        "critic_optimizers": [
            optimizer.state_dict()
            for optimizer in trainer.critic_optimizers
        ],
        "lambdas": trainer.lagrange_manager.lambdas,
        "previous_costs": trainer.lagrange_manager.prev_j_costs,
        "enabled_costs": trainer.enabled_costs,
        **model_metadata(trainer.env, trainer.actor),
    }
    if extra:
        checkpoint.update(extra)
    torch.save(checkpoint, model_path)
    return model_path


def save_imitation_network(env, actor, critics, history):
    """Save the imitated actor so it can be reused or validated on its own.

    Args:
        env: Training environment.
        actor: Imitated actor.
        critics: Critics with the observation normalization installed.
        history: Metric dictionaries returned by the imitation stage.

    Returns:
        Path to the saved model file.
    """
    model_path, timestamp = model_path_for(env.num_phases, "_imitacao")
    torch.save(
        {
            "timestamp": timestamp,
            "episode": 0,
            "actor": actor.state_dict(),
            "critics": critics.state_dict(),
            "ppo_hyperparameters": PPO_HYPERPARAMETERS,
            "imitation_settings": IMITATION_SETTINGS,
            "expert_controller_gains": EXPERT_CONTROLLER_GAINS,
            "imitation_history": history,
            "enabled_costs": enabled_costs(),
            **model_metadata(env, actor),
        },
        model_path,
    )
    return model_path


def create_validation_env(
    checkpoint,
    duration=VALIDATION_DURATION,
    time_step=SIMULATION_TIME_STEP,
    control_substeps=CONTROL_SUBSTEPS,
):
    """Create the validation environment from saved model configuration.

    Checkpoints saved before the extended observation existed do not record
    the new flags; they are rebuilt with the original observation layout.

    Args:
        checkpoint: Loaded model checkpoint dictionary.
        duration: Simulated time of the validation episode in seconds.
        time_step: Solver integration period in seconds.
        control_substeps: Solver steps held for each controller action.

    Returns:
        MMC environment configured for the validation episode.
    """
    return create_mmc_env(
        episode_duration=duration,
        time_step=time_step,
        control_substeps=control_substeps,
        num_phases=checkpoint.get("num_phases", NUM_PHASES),
        num_submodules_per_arm=checkpoint.get(
            "num_submodules_per_arm", NUM_SUBMODULES_PER_ARM
        ),
        dc_link_voltage=checkpoint.get("dc_link_voltage", DC_LINK_VOLTAGE),
        capacitance=checkpoint.get("capacitance", CAPACITANCE),
        arm_resistance=checkpoint.get("arm_resistance", ARM_RESISTANCE),
        arm_inductance=checkpoint.get("arm_inductance", ARM_INDUCTANCE),
        filter_resistance=checkpoint.get(
            "filter_resistance", FILTER_RESISTANCE
        ),
        filter_inductance=checkpoint.get(
            "filter_inductance", FILTER_INDUCTANCE
        ),
        current_base=checkpoint.get("current_base", CURRENT_BASE),
        voltage_base=checkpoint.get("voltage_base", VOLTAGE_BASE),
        include_current_reference_in_observation=checkpoint.get(
            "include_current_reference_in_observation", True
        ),
        voltage_ripple_limit=checkpoint.get(
            "voltage_ripple_limit", VOLTAGE_RIPPLE_LIMIT
        ),
        circulating_current_limit_pu=checkpoint.get(
            "circulating_current_limit_pu", CIRCULATING_CURRENT_LIMIT_PU
        ),
        include_reference_quadrature_in_observation=checkpoint.get(
            "include_reference_quadrature_in_observation", False
        ),
        include_arm_currents_in_observation=checkpoint.get(
            "include_arm_currents_in_observation", False
        ),
        include_capacitor_voltage_ranks_in_observation=checkpoint.get(
            "include_capacitor_voltage_ranks_in_observation", False
        ),
        capacitor_voltage_deviation_scale=checkpoint.get(
            "capacitor_voltage_deviation_scale", None
        ),
    )


def load_actor_from_checkpoint(checkpoint, env):
    """Rebuild the actor saved in a checkpoint for a given environment.

    Args:
        checkpoint: Loaded model checkpoint dictionary.
        env: Environment with the checkpoint's observation layout.

    Returns:
        Actor in evaluation mode with the saved weights.
    """
    hyperparameters = checkpoint.get("ppo_hyperparameters", PPO_HYPERPARAMETERS)
    saved_architecture = checkpoint.get("actor_architecture")
    if saved_architecture is None:
        autoencoder_settings = {"enabled": False}
        classifier_settings = CLASSIFIER_SETTINGS
    else:
        autoencoder_settings = {
            "enabled": saved_architecture.get("autoencoder_enabled", False),
            "latent_dim": saved_architecture.get(
                "latent_dim", AUTOENCODER_SETTINGS["latent_dim"]
            ),
        }
        classifier_settings = {
            "depth": saved_architecture.get(
                "classifier_depth", CLASSIFIER_SETTINGS["depth"]
            ),
            "width": saved_architecture.get(
                "classifier_width", CLASSIFIER_SETTINGS["width"]
            ),
        }
    actor = build_actor(
        env.observation_space.shape[0],
        env.action_space.nvec.size,
        hyperparameters,
        normalize=checkpoint.get("normalize_observations", False),
        autoencoder_settings=autoencoder_settings,
        classifier_settings=classifier_settings,
    )
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()
    return actor


def validate_saved_actor(
    model_path,
    amplitude=REFERENCE_AMPLITUDE,
    phase_degrees=REFERENCE_PHASE_DEGREES,
    deterministic=True,
    duration=VALIDATION_DURATION,
):
    """Reload a trained actor and run one inference-only simulation.

    Args:
        model_path: Model file to validate.
        amplitude: Peak reference current in amperes.
        phase_degrees: Reference phase in degrees.
        deterministic: Use the most probable action (as in the PSIM C Block)
            instead of sampling the policy.
        duration: Simulated time in seconds.

    Returns:
        Dictionary containing summary validation metrics.
    """
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    seed = checkpoint.get("seed", SEED)
    set_random_seed(seed)
    num_phases = checkpoint.get("num_phases", NUM_PHASES)
    validation_env = create_validation_env(checkpoint, duration=duration)
    reference = SinusoidalReference(
        amplitude, REFERENCE_FREQUENCY, phase_degrees, num_phases=num_phases
    )
    actor = load_actor_from_checkpoint(checkpoint, validation_env)

    options = {"current_reference": reference(0.0)}
    if validation_env.include_reference_quadrature_in_observation:
        options["current_reference_quadrature"] = reference.quadrature(0.0)
    observation, _ = validation_env.reset(seed=seed, options=options)
    rewards = []
    voltage_costs = []
    circulating_costs = []
    reference_values = []
    load_current_values = []
    capacitor_voltages = []
    circulating_currents = []

    with torch.no_grad():
        while True:
            if deterministic:
                action_array = greedy_action(actor, observation)
            else:
                action, _, _ = actor.get_action_and_value(
                    torch.as_tensor(observation, dtype=torch.float32)
                )
                action_array = action.detach().cpu().numpy()

            simulation_time = validation_env._simulation_time
            validation_env.set_current_reference(
                reference(simulation_time),
                quadrature=reference.quadrature(simulation_time),
            )
            observation, reward, terminated, truncated, info = validation_env.step(
                action_array
            )

            rewards.append(float(reward))
            voltage_costs.append(float(info["cost_voltage_ripple"]))
            circulating_costs.append(
                float(info["cost_circulating_current"])
            )
            reference_values.append(info["current_reference"])
            load_current_values.append(info["phase_outputs"][:, 2])
            capacitor_voltages.append(
                validation_env.get_measurements()["capacitor_voltages"]
            )
            circulating_currents.append(info["phase_outputs"][:, 1])

            if terminated or truncated:
                break

    reference_values = np.asarray(reference_values)
    load_current_values = np.asarray(load_current_values)
    tracking_error = reference_values - load_current_values
    capacitor_voltages = np.asarray(capacitor_voltages)
    circulating_currents = np.asarray(circulating_currents)
    steady = slice(len(rewards) // 3, len(rewards))
    nominal_voltage = validation_env.voltage_base

    summary = {
        "steps": len(rewards),
        "duration": float(validation_env._simulation_time),
        "mean_reward": float(np.mean(rewards)),
        "rms_tracking_error": float(
            np.sqrt(np.mean(tracking_error ** 2))
        ),
        "steady_rms_tracking_error": float(
            np.sqrt(np.mean(tracking_error[steady] ** 2))
        ),
        "mean_voltage_ripple_cost": float(np.mean(voltage_costs)),
        "mean_circulating_cost": float(np.mean(circulating_costs)),
        "max_voltage_deviation": float(
            np.max(np.abs(capacitor_voltages - nominal_voltage)) / nominal_voltage
        ),
        "steady_min_capacitor_voltage": float(np.min(capacitor_voltages[steady])),
        "steady_max_capacitor_voltage": float(np.max(capacitor_voltages[steady])),
        "steady_mean_capacitor_voltage": float(np.mean(capacitor_voltages[steady])),
        "steady_mean_circulating_current": float(
            np.mean(circulating_currents[steady])
        ),
    }
    return summary


def print_validation_summary(summary, title):
    """Print the validation metrics in Portuguese.

    Args:
        summary: Dictionary returned by ``validate_saved_actor``.
        title: Heading printed before the metrics.
    """
    print(title)
    print(f"  Passos de controle: {summary['steps']}")
    print(f"  Tempo simulado: {summary['duration']:.6f} s")
    print(f"  Recompensa média: {summary['mean_reward']:.6f}")
    print(
        "  RMS do erro de rastreamento: "
        f"{summary['rms_tracking_error']:.6f} A "
        f"(regime: {summary['steady_rms_tracking_error']:.6f} A)"
    )
    print(
        "  Tensões dos capacitores em regime: "
        f"{summary['steady_min_capacitor_voltage']:.1f} a "
        f"{summary['steady_max_capacitor_voltage']:.1f} V, média "
        f"{summary['steady_mean_capacitor_voltage']:.1f} V "
        f"(desvio máximo {100 * summary['max_voltage_deviation']:.2f} %)"
    )
    print(
        "  Componente CC da corrente circulante: "
        f"{summary['steady_mean_circulating_current']:.2f} A"
    )
    print(
        "  Custo médio de ripple: "
        f"{summary['mean_voltage_ripple_cost']:.6f}"
    )
    print(
        "  Custo médio da corrente circulante: "
        f"{summary['mean_circulating_cost']:.6f}",
        flush=True,
    )


class TeeStream:
    """Write text to both a terminal stream and a training log file."""

    def __init__(self, terminal_stream, log_file):
        """Store the terminal stream and the shared log file."""
        self.terminal_stream = terminal_stream
        self.log_file = log_file

    def write(self, text):
        """Write and flush text to the terminal and log destinations."""
        self.terminal_stream.write(text)
        self.log_file.write(text)
        self.log_file.flush()
        return len(text)

    def flush(self):
        """Flush both output destinations."""
        self.terminal_stream.flush()
        self.log_file.flush()

    def isatty(self):
        """Return whether the original terminal stream is interactive."""
        return self.terminal_stream.isatty()

    def __getattr__(self, name):
        """Delegate other stream attributes to the original terminal."""
        return getattr(self.terminal_stream, name)


def run_with_logging(training_function):
    """Run training while mirroring standard output and errors to a log.

    Args:
        training_function: Callable that executes the training pipeline.

    Returns:
        The value returned by ``training_function``.
    """
    logs_directory = PROJECT_DIRECTORY / "logs"
    logs_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = logs_directory / f"training_{timestamp}.log"

    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        stdout_tee = TeeStream(sys.stdout, log_file)
        stderr_tee = TeeStream(sys.stderr, log_file)
        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            print(f"Log do treinamento: {log_path}", flush=True)
            try:
                return training_function()
            except SystemExit as error:
                if error.code is not None and not isinstance(error.code, int):
                    print(error.code, file=sys.stderr, flush=True)
                raise
            except BaseException as error:
                traceback.print_exception(
                    type(error), error, error.__traceback__, file=sys.stderr
                )
                raise SystemExit(
                    130 if isinstance(error, KeyboardInterrupt) else 1
                ) from None


def load_pretrained_networks(actor, critics, model_path, env):
    """Load actor and critic weights after checking environment dimensions.

    Args:
        actor: Actor configured for the active training environment.
        critics: Unified critics configured for the active environment.
        model_path: Checkpoint file containing saved actor and critic weights.
        env: Training environment used to verify observation and action sizes.

    Returns:
        Loaded checkpoint dictionary.

    Raises:
        ValueError: Checkpoint metadata or required weights are missing.
        RuntimeError: Saved weights do not match the network architectures.
    """
    checkpoint = torch.load(
        model_path, map_location="cpu", weights_only=False
    )
    expected_dimensions = {
        "num_phases": env.num_phases,
        "observation_dim": env.observation_space.shape[0],
        "num_submodules": env.action_space.nvec.size,
    }
    for key, expected_value in expected_dimensions.items():
        saved_value = checkpoint.get(key)
        if saved_value is not None and saved_value != expected_value:
            raise ValueError(
                f"Checkpoint {key} ({saved_value}) does not match "
                f"training environment ({expected_value})"
            )
    for key in ("actor", "critics"):
        if key not in checkpoint:
            raise ValueError(f"Checkpoint does not contain {key} weights")

    actor.load_state_dict(checkpoint["actor"])
    critics.load_state_dict(checkpoint["critics"])
    return checkpoint


def load_pre_trained_lambdas(trainer, checkpoint):
    """Load saved Lagrange multipliers into the active constraint manager.

    Args:
        trainer: PPO-EAL trainer containing the active Lagrange manager.
        checkpoint: Pre-trained model checkpoint containing saved lambdas.

    Raises:
        ValueError: The lambda values are missing, malformed, or inconsistent
            with the number of active constraint entries.
    """
    if "lambdas" not in checkpoint:
        raise ValueError("Pre-trained checkpoint does not contain lambdas")

    saved_lambdas = torch.as_tensor(
        checkpoint["lambdas"], dtype=torch.float32
    ).detach().cpu().reshape(-1)
    expected_count = len(trainer.enabled_costs)
    if saved_lambdas.numel() != expected_count:
        raise ValueError(
            f"Checkpoint lambdas ({saved_lambdas.numel()}) do not match "
            f"the training constraints ({expected_count})"
        )
    if not torch.isfinite(saved_lambdas).all():
        raise ValueError("Pre-trained lambdas must contain finite values")

    enabled_mask = torch.as_tensor(
        trainer.enabled_costs, dtype=torch.bool
    )
    trainer.lagrange_manager.lambdas = (
        torch.clamp(saved_lambdas, min=0.0) * enabled_mask
    )


def run_imitation_stage(training_env, actor, critics):
    """Pretrain the actor by imitating the classical controller.

    Args:
        training_env: Training environment (randomized initial states).
        actor: Actor trained in place.
        critics: Critics that receive the same observation normalization.

    Returns:
        Path of the saved imitated model.
    """
    expert = create_expert_controller(training_env)
    reference = RandomizedPhaseReference(
        num_phases=NUM_PHASES,
        amplitude_range=REFERENCE_AMPLITUDE_RANGE,
        frequency_range=REFERENCE_FREQUENCY_RANGE,
        phase_range=REFERENCE_PHASE_RANGE,
        random_generator=np.random.default_rng(SEED + 1),
    )
    history, statistics = run_imitation_pretraining(
        training_env,
        expert,
        reference,
        actor,
        IMITATION_SETTINGS,
        random_generator=np.random.default_rng(SEED + 2),
    )
    set_observation_statistics(
        [critics],
        statistics["mean"],
        statistics["std"],
        min_std=IMITATION_SETTINGS["normalizer_min_std"],
    )
    model_path = save_imitation_network(training_env, actor, critics, history)
    print(f"Ator imitado salvo em: {model_path}", flush=True)
    return model_path


def main(profile_name="model3", run_id=None):
    """Train one configured profile, save it, and validate the best actor."""
    if profile_name not in TRAINING_PROFILES:
        raise ValueError(f"Unknown training profile: {profile_name}")
    if run_id is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("run_id may contain only letters, digits, '_' and '-'")
    profile = TRAINING_PROFILES[profile_name]
    PPO_HYPERPARAMETERS["weight_decay"] = profile["weight_decay"]
    AUTOENCODER_SETTINGS["enabled"] = profile["autoencoder_enabled"]
    model_suffix = f"_{run_id}" if run_id else ""

    start_time = monotonic()
    torch.set_num_threads(TORCH_NUM_THREADS)
    set_random_seed(SEED)
    training_env = create_training_env()
    training_env.reset(seed=SEED)
    observation_dim = training_env.observation_space.shape[0]
    num_submodules = training_env.action_space.nvec.size
    actor = build_actor(
        observation_dim, num_submodules, PPO_HYPERPARAMETERS, NORMALIZE_OBSERVATIONS
    )
    critics = build_critics(
        observation_dim, PPO_HYPERPARAMETERS, NORMALIZE_OBSERVATIONS
    )
    pretrained_checkpoint = None
    if PRETRAINED_MODEL_PATH is not None:
        pretrained_checkpoint = load_pretrained_networks(
            actor, critics, PRETRAINED_MODEL_PATH, training_env
        )
        print(
            f"Inicializando ator e críticos com: {PRETRAINED_MODEL_PATH} "
            "(otimizadores e multiplicadores de Lagrange serão reiniciados)",
            flush=True,
        )
    elif RUN_IMITATION_PRETRAINING:
        run_imitation_stage(training_env, actor, critics)

    comparison_env = create_mmc_env(episode_duration=EVALUATION_DURATION)
    expert = create_expert_controller(comparison_env)
    expert_evaluation = evaluate_expert(expert)
    recovery_baseline = (
        expert_evaluation["recovery_cost_1"],
        expert_evaluation["recovery_cost_2"],
    )
    print(
        "Controlador clássico nos casos de avaliação (referência de comparação): "
        f"{format_evaluation(expert_evaluation, include_verdict=False)}",
        flush=True,
    )
    tracker = BestActorTracker()
    initial_evaluation = evaluate_actor(actor, recovery_baseline=recovery_baseline)
    tracker.consider(actor, critics, 0, initial_evaluation)
    print(
        f"Avaliação antes do PPO-EAL: {format_evaluation(initial_evaluation)}",
        flush=True,
    )

    reference = RandomizedPhaseReference(
        num_phases=NUM_PHASES,
        amplitude_range=REFERENCE_AMPLITUDE_RANGE,
        frequency_range=REFERENCE_FREQUENCY_RANGE,
        phase_range=REFERENCE_PHASE_RANGE,
        random_generator=np.random.default_rng(SEED),
    )
    trainer = PPOEALTrainer(
        env=training_env,
        hyperparameters=PPO_HYPERPARAMETERS,
        device=None,
        actor=actor,
        critics=critics,
        current_reference=reference,
        enabled_costs=enabled_costs(),
    )
    if ENABLE_LOAD_PRE_TRAINED_LAMBDAS:
        if pretrained_checkpoint is None:
            raise ValueError(
                "ENABLE_LOAD_PRE_TRAINED_LAMBDAS requires PRETRAINED_MODEL_PATH"
            )
        load_pre_trained_lambdas(trainer, pretrained_checkpoint)
        print(
            "Multiplicadores de Lagrange pré-treinados carregados: "
            f"{trainer.lagrange_manager.lambdas.tolist()}",
            flush=True,
        )

    def evaluate_during_training(iteration, metrics, active_trainer):
        """Evaluate the greedy actor periodically and keep the best one.

        Args:
            iteration: Number of completed PPO iterations.
            metrics: Metrics of the iteration (not used here).
            active_trainer: Trainer whose actor and critics are evaluated.
        """
        if iteration % EVALUATION_INTERVAL != 0:
            return
        evaluation = evaluate_actor(
            active_trainer.actor, recovery_baseline=recovery_baseline
        )
        improved = tracker.consider(
            active_trainer.actor, active_trainer.critics, iteration, evaluation
        )
        print(
            f"Avaliação na iteração {iteration}: {format_evaluation(evaluation)}"
            + (" | novo melhor modelo" if improved else ""),
            flush=True,
        )

    ppo_time_budget = None
    if TRAINING_TIME_BUDGET_HOURS is not None:
        ppo_time_budget = max(
            0.0,
            TRAINING_TIME_BUDGET_HOURS * 3600.0
            - (monotonic() - start_time)
            - FINAL_STAGE_RESERVE_SECONDS,
        )
        print(
            "Tempo disponível para o ajuste fino PPO-EAL: "
            f"{format_duration(ppo_time_budget)} (duração total prevista: "
            f"{TRAINING_TIME_BUDGET_HOURS:g} h; limite de {TRAINING_EPISODES} "
            "iterações)",
            flush=True,
        )
    history = trainer.train(
        episodes=TRAINING_EPISODES,
        checkpoint_dir=PROJECT_DIRECTORY / "checkpoints",
        checkpoint_interval=CHECKPOINT_INTERVAL,
        log_interval=LOG_INTERVAL,
        rollout_log_interval=ROLLOUT_LOG_INTERVAL,
        minibatch_log_interval=MINIBATCH_LOG_INTERVAL,
        iteration_callback=evaluate_during_training,
        time_budget_seconds=ppo_time_budget,
        early_stopping_reward_threshold=(
            profile["early_stopping_reward_threshold"]
        ),
        early_stopping_cost_threshold=(profile["early_stopping_cost_threshold"]),
    )

    last_path = save_trained_network(
        trainer,
        completed_iterations=len(history),
        suffix=f"_ultima_iteracao{model_suffix}",
    )
    print(f"Rede da última iteração salva em: {last_path}")
    trainer.actor.load_state_dict(tracker.actor_state)
    trainer.critics.load_state_dict(tracker.critics_state)
    model_path = save_trained_network(
        trainer,
        completed_iterations=len(history),
        suffix=model_suffix,
        extra={
            "training_profile": profile_name,
            "best_iteration": tracker.iteration,
            "best_evaluation": tracker.evaluation,
        },
    )
    print(
        f"Melhor rede (iteração {tracker.iteration}) salva em: {model_path}",
        flush=True,
    )

    for amplitude, phase_degrees in (
        (REFERENCE_AMPLITUDE, REFERENCE_PHASE_DEGREES),
        EVALUATION_REFERENCES[0],
    ):
        summary = validate_saved_actor(
            model_path, amplitude=amplitude, phase_degrees=phase_degrees
        )
        print_validation_summary(
            summary,
            f"Validação de {VALIDATION_DURATION:.1f} s com {amplitude:.0f} A e "
            f"{phase_degrees:.0f} graus (agente em modo inferência):",
        )
    print(
        f"Tempo total de execução: {format_duration(monotonic() - start_time)}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=tuple(TRAINING_PROFILES),
        default="model3",
        help="Training configuration to use (default: model3).",
    )
    parser.add_argument(
        "--run-id",
        help="Optional identifier appended to the saved checkpoint names.",
    )
    arguments = parser.parse_args()
    run_with_logging(lambda: main(arguments.profile, arguments.run_id))
