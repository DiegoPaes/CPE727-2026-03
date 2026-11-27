"""Train and validate PPO-EAL control for the configurable-phase MMC."""

from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.MMCEnv import MMCEnv
from src.ppo_eal_networks import FlexibleActor, MLPActorBackbone
from src.ppo_eal_training import PPOEALTrainer


PROJECT_DIRECTORY = Path(__file__).resolve().parent
REFERENCE_AMPLITUDE = 100.0
REFERENCE_FREQUENCY = 60.0
NUM_PHASES = 1
TRAINING_EPISODES = 1000
VALIDATION_DURATION = 0.1
ENABLE_VOLTAGE_RIPPLE_COST = False
ENABLE_CIRCULATING_CURRENT_COST = False
VOLTAGE_RIPPLE_LIMIT = 0.5
CIRCULATING_CURRENT_LIMIT_PU = 1.0
PPO_HYPERPARAMETERS = {
    "actor_depth": 5,
    "actor_width": 256,
    "actor_learning_rate": 1e-3,
    "actor_activation": nn.ReLU,
    "critic_depth": 3,
    "critic_width": 256,
    "critic_learning_rate": 1e-2,
    "critic_activation": nn.ReLU,
    "lambda_initial_value": 0.0,
    "lambda_learning_rate": 1e-2,
    "lambda_momentum": 0.1,
    "cost_tolerances": (0.1, 0.1),
    "beta_penalty": 1.0,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "ppo_clip_epsilon": 0.2,
    "advantage_norm_epsilon": 1e-8,
    "rollout_steps": 800,
    "ppo_epochs": 10,
    "minibatch_size": 800,
}
CHECKPOINT_INTERVAL = 50
LOG_INTERVAL = 10
ROLLOUT_LOG_INTERVAL = 100
MINIBATCH_LOG_INTERVAL = 10


def enabled_costs():
    """Return the active constraint-cost switches in PPO-EAL cost order."""
    return (
        ENABLE_VOLTAGE_RIPPLE_COST,
        ENABLE_CIRCULATING_CURRENT_COST,
    )


def create_mmc_env(
    episode_duration=0.1,
    num_phases=NUM_PHASES,
    voltage_ripple_limit=VOLTAGE_RIPPLE_LIMIT,
    circulating_current_limit_pu=CIRCULATING_CURRENT_LIMIT_PU,
):
    """Create an MMC environment using the configured physical limits."""
    return MMCEnv(
        episode_duration=episode_duration,
        num_phases=num_phases,
        voltage_ripple_limit=voltage_ripple_limit,
        circulating_current_limit_pu=circulating_current_limit_pu,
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
        angular_frequency * time + phase_angles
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
            "num_phases": trainer.env.num_phases,
            "enabled_costs": trainer.enabled_costs,
            "voltage_ripple_limit": VOLTAGE_RIPPLE_LIMIT,
            "circulating_current_limit_pu": CIRCULATING_CURRENT_LIMIT_PU,
            "observation_dim": trainer.env.observation_space.shape[0],
            "num_submodules": trainer.env.action_space.nvec.size,
        },
        model_path,
    )
    return model_path


def validate_saved_actor(model_path):
    """Reload a trained actor and run one 0.1-second inference-only simulation.

    Args:
        model_path: Timestamped model file to validate.

    Returns:
        Dictionary containing summary validation metrics.
    """
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    num_phases = checkpoint.get("num_phases", NUM_PHASES)
    validation_env = create_mmc_env(
        episode_duration=VALIDATION_DURATION,
        num_phases=num_phases,
        voltage_ripple_limit=checkpoint.get(
            "voltage_ripple_limit", VOLTAGE_RIPPLE_LIMIT
        ),
        circulating_current_limit_pu=checkpoint.get(
            "circulating_current_limit_pu", CIRCULATING_CURRENT_LIMIT_PU
        ),
    )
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
            action, _, _ = actor.get_action_and_value(state)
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


def main():
    """Train the PPO-EAL agent, save it, and validate it from disk."""
    training_env = create_mmc_env(num_phases=NUM_PHASES)
    reference = partial(balanced_phase_reference, num_phases=NUM_PHASES)
    trainer = PPOEALTrainer(
        env=training_env,
        hyperparameters=PPO_HYPERPARAMETERS,
        device=None,
        current_reference=reference,
        enabled_costs=enabled_costs(),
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
