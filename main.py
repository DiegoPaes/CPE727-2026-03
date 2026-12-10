"""Train and validate PPO-EAL control for the configurable-phase MMC."""

from datetime import datetime
from functools import partial
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from src.MMCEnv import MMCEnv
from src.ppo_eal_networks import (
    FlexibleActor,
    MLPActorBackbone,
    UnifiedCritics,
)
from src.ppo_eal_training import PPOEALTrainer


PROJECT_DIRECTORY = Path(__file__).resolve().parent
SEED = 42

# Parametros eletricos do MMC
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
REFERENCE_AMPLITUDE = 70.0 # usado apenas na validação de 0.1 s, durante o treinamento a referencia é randomizada
REFERENCE_FREQUENCY = 60.0  #usado apenas na validação de 0.1 s, durante o treinamento a referencia é randomizada
REFERENCE_PHASE_DEGREES = 230.0
REFERENCE_AMPLITUDE_RANGE = (99.99, 100.01)
REFERENCE_FREQUENCY_RANGE = (59.99, 60.01)
REFERENCE_PHASE_RANGE = (0.0, 0.001)

# Configuracao da simulacao e seguranca
TRAINING_EPISODES = 3000
SIMULATION_TIME_STEP = 1e-6
CONTROL_SUBSTEPS = 50
VALIDATION_DURATION = 0.1
ENABLE_VOLTAGE_RIPPLE_COST = True
ENABLE_CIRCULATING_CURRENT_COST = False
ENABLE_LOAD_PRE_TRAINED_LAMBDAS = True
INCLUDE_CURRENT_REFERENCE_IN_OBSERVATION = True
VOLTAGE_RIPPLE_LIMIT = 0.04
CIRCULATING_CURRENT_LIMIT_PU = 0.04
PRETRAINED_MODEL_PATH = (
    PROJECT_DIRECTORY
    / "models"
    # / "ppo_eal_mmc_monofasico_20261201_233257.pt"
    / "ppo_eal_mmc_monofasico_20261129_172753_basic.pt" # esse funciona muito bem
    #/ "ppo_eal_mmc_monofasico_20261209_135957.pt" 
    # / "ppo_eal_mmc_monofasico_20261210_003751.pt"
)
# PRETRAINED_MODEL_PATH = (
#     PROJECT_DIRECTORY
#     / "checkpoints"
#     / "ppo_eal_iteration_0750.pt"
# )
# PRETRAINED_MODEL_PATH = None  # descomente para treinar do zero

# Hiperparametros do modelo PPO-EAL
PPO_HYPERPARAMETERS = {
    "actor_depth": 5,
    "actor_width": 256,
    "actor_learning_rate": 5e-5,#1e-4,
    "actor_activation": nn.ReLU,
    "critic_depth": 3,
    "critic_width": 256,
    "critic_learning_rate": 5e-4, #1e-3
    "critic_activation": nn.ReLU,
    "lambda_initial_value": 3.0,
    "lambda_learning_rate": 2e-4, #1e-2,
    "lambda_momentum": 0.05, #0.1,
    "cost_tolerances": (0.01, 0.01), # excesso relativo medio tolerado por rollout (ripple e corrente circulante)
    "beta_penalty": 1.0,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ppo_clip_epsilon": 0.2,
    "advantage_norm_epsilon": 1e-8,
    "entropy_coefficient": 1e-2,#1e-3,
    "target_kl": 0.01, #0.03,
    "rollout_steps": 800,
    "ppo_epochs": 10,
    "minibatch_size": 800,
}
CHECKPOINT_INTERVAL = 50
LOG_INTERVAL = 10
ROLLOUT_LOG_INTERVAL = 100
MINIBATCH_LOG_INTERVAL = 10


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
):
    """Create an MMC environment using the configured physical limits."""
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
    )


def create_training_env():
    """Create an MMC environment with one physical episode per PPO rollout."""
    control_interval = SIMULATION_TIME_STEP * CONTROL_SUBSTEPS
    episode_duration = (
        PPO_HYPERPARAMETERS["rollout_steps"] * control_interval
    )
    return create_mmc_env(
        episode_duration=episode_duration,
        time_step=SIMULATION_TIME_STEP,
        control_substeps=CONTROL_SUBSTEPS,
        num_phases=NUM_PHASES,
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

    def __call__(self, time):
        """Return instantaneous phase references for the active episode."""
        if self.amplitude is None:
            raise RuntimeError("Call reset_episode() before generating a reference")
        angular_frequency = 2 * np.pi * self.frequency
        phase_offsets = -2 * np.pi * np.arange(self.num_phases) / self.num_phases
        return self.amplitude * np.sin(
            angular_frequency * time + self.phase + phase_offsets
        )


def save_trained_network(trainer, completed_iterations):
    """Save the trained actor, critics, and training configuration.

    Args:
        trainer: PPO-EAL trainer containing the trained networks.
        completed_iterations: Number of PPO training iterations completed.

    Returns:
        Path to the phase-tagged timestamped model file.
    """
    models_directory = PROJECT_DIRECTORY / "models"
    models_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    num_phases = trainer.env.num_phases
    phase_label = {
        1: "monofasico",
        3: "trifasico",
    }.get(num_phases, f"{num_phases}fases")
    model_path = models_directory / (
        f"ppo_eal_mmc_{phase_label}_{timestamp}.pt"
    )

    torch.save(
        {
            "timestamp": timestamp,
            "episode": completed_iterations,
            "seed": SEED,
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
            "reference_amplitude": REFERENCE_AMPLITUDE,
            "reference_frequency": REFERENCE_FREQUENCY,
            "reference_phase_degrees": REFERENCE_PHASE_DEGREES,
            "reference_amplitude_range": REFERENCE_AMPLITUDE_RANGE,
            "reference_frequency_range": REFERENCE_FREQUENCY_RANGE,
            "reference_phase_range": REFERENCE_PHASE_RANGE,
            "num_phases": trainer.env.num_phases,
            "num_submodules_per_arm": NUM_SUBMODULES_PER_ARM,
            "dc_link_voltage": DC_LINK_VOLTAGE,
            "capacitance": CAPACITANCE,
            "arm_resistance": ARM_RESISTANCE,
            "arm_inductance": ARM_INDUCTANCE,
            "filter_resistance": FILTER_RESISTANCE,
            "filter_inductance": FILTER_INDUCTANCE,
            "current_base": CURRENT_BASE,
            "voltage_base": VOLTAGE_BASE,
            "include_current_reference_in_observation": (
                trainer.env.include_current_reference_in_observation
            ),
            "enabled_costs": trainer.enabled_costs,
            "voltage_ripple_limit": VOLTAGE_RIPPLE_LIMIT,
            "circulating_current_limit_pu": CIRCULATING_CURRENT_LIMIT_PU,
            "observation_dim": trainer.env.observation_space.shape[0],
            "num_submodules": trainer.env.action_space.nvec.size,
        },
        model_path,
    )
    return model_path


def create_validation_env(checkpoint):
    """Create the validation environment from saved model configuration.

    Args:
        checkpoint: Loaded model checkpoint dictionary.

    Returns:
        MMC environment configured for the validation episode.
    """
    return create_mmc_env(
        episode_duration=VALIDATION_DURATION,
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
    )


def validate_saved_actor(model_path):
    """Reload a trained actor and run one 0.1-second inference-only simulation.

    Args:
        model_path: Timestamped model file to validate.

    Returns:
        Dictionary containing summary validation metrics.
    """
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    seed = checkpoint.get("seed", SEED)
    set_random_seed(seed)
    num_phases = checkpoint.get("num_phases", NUM_PHASES)
    validation_env = create_validation_env(checkpoint)
    reference = partial(balanced_phase_reference, num_phases=num_phases)

    hyperparameters = checkpoint.get(
        "ppo_hyperparameters", PPO_HYPERPARAMETERS
    )
    actor = FlexibleActor(
        validation_env.action_space.nvec.size,
        MLPActorBackbone(
            validation_env.observation_space.shape[0],
            hidden_dims=[hyperparameters["actor_width"]]
            * hyperparameters["actor_depth"],
            activation_fn=hyperparameters["actor_activation"],
        ),
    )
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()

    observation, _ = validation_env.reset(
        seed=seed,
        options={"current_reference": reference(0.0)}
    )
    rewards = []
    voltage_costs = []
    circulating_costs = []
    reference_values = []
    load_current_values = []

    with torch.no_grad():
        while True:
            state = torch.as_tensor(
                observation, dtype=torch.float32, device="cpu"
            )
            action, _, _ = actor.get_action_and_value(state, action=None)
            action_array = action.detach().cpu().numpy()

            simulation_time = validation_env._simulation_time
            validation_env.set_current_reference(
                reference(simulation_time)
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

            if terminated or truncated:
                break

    reference_values = np.asarray(reference_values)
    load_current_values = np.asarray(load_current_values)
    tracking_error = reference_values - load_current_values

    summary = {
        "steps": len(rewards),
        "duration": float(validation_env._simulation_time),
        "mean_reward": float(np.mean(rewards)),
        "rms_tracking_error": float(
            np.sqrt(np.mean(tracking_error ** 2))
        ),
        "mean_voltage_ripple_cost": float(np.mean(voltage_costs)),
        "mean_circulating_cost": float(np.mean(circulating_costs)),
    }
    return summary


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


def main():
    """Train the PPO-EAL agent, save it, and validate it from disk."""
    set_random_seed(SEED)
    training_env = create_training_env()
    training_env.reset(seed=SEED)
    actor = None
    critics = None
    pretrained_checkpoint = None
    if PRETRAINED_MODEL_PATH is not None:
        actor = FlexibleActor(
            training_env.action_space.nvec.size,
            MLPActorBackbone(
                training_env.observation_space.shape[0],
                hidden_dims=[PPO_HYPERPARAMETERS["actor_width"]]
                * PPO_HYPERPARAMETERS["actor_depth"],
                activation_fn=PPO_HYPERPARAMETERS["actor_activation"],
            ),
        )
        critics = UnifiedCritics(
            training_env.observation_space.shape[0],
            hidden_dims=[PPO_HYPERPARAMETERS["critic_width"]]
            * PPO_HYPERPARAMETERS["critic_depth"],
            activation_fn=PPO_HYPERPARAMETERS["critic_activation"],
        )
        pretrained_checkpoint = load_pretrained_networks(
            actor, critics, PRETRAINED_MODEL_PATH, training_env
        )
        print(
            f"Inicializando ator e críticos com: {PRETRAINED_MODEL_PATH} "
            "(otimizadores e multiplicadores de Lagrange serão reiniciados)",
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
    history = trainer.train(
        episodes=TRAINING_EPISODES,
        checkpoint_dir=PROJECT_DIRECTORY / "checkpoints",
        checkpoint_interval=CHECKPOINT_INTERVAL,
        log_interval=LOG_INTERVAL,
        rollout_log_interval=ROLLOUT_LOG_INTERVAL,
        minibatch_log_interval=MINIBATCH_LOG_INTERVAL,
    )

    model_path = save_trained_network(
        trainer, completed_iterations=len(history)
    )
    print(f"Rede treinada salva em: {model_path}")

    summary = validate_saved_actor(model_path)
    print("Validação de 0.1 s concluída (agente em modo inferência):")
    print(f"  Passos de controle: {summary['steps']}")
    print(f"  Tempo simulado: {summary['duration']:.6f} s")
    print(f"  Recompensa média: {summary['mean_reward']:.6f}")
    print(
        "  RMS do erro de rastreamento: "
        f"{summary['rms_tracking_error']:.6f} A"
    )
    print(
        "  Custo médio de ripple: "
        f"{summary['mean_voltage_ripple_cost']:.6f}"
    )
    print(
        "  Custo médio da corrente circulante: "
        f"{summary['mean_circulating_cost']:.6f}"
    )


if __name__ == "__main__":
    main()
