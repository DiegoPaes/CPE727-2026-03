"""Train and validate PPO-EAL control for the three-phase MMC."""

from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src.MMCEnv import MMCEnv
from src.ppo_eal_training import PPOEALTrainer


REFERENCE_AMPLITUDE = 100.0
REFERENCE_FREQUENCY = 60.0
TRAINING_EPISODES = 1000
ROLLOUT_STEPS = 2000
PPO_EPOCHS = 5
MINI_BATCH_SIZE = 1000
VALIDATION_DURATION = 0.1
ENABLE_VOLTAGE_RIPPLE_COST = False
ENABLE_CIRCULATING_CURRENT_COST = False
VOLTAGE_RIPPLE_LIMIT = 0.01
CIRCULATING_CURRENT_LIMIT_PU = 0.05


def enabled_costs():
    """Return the active constraint-cost switches in PPO-EAL cost order."""
    return (
        ENABLE_VOLTAGE_RIPPLE_COST,
        ENABLE_CIRCULATING_CURRENT_COST,
    )


def create_mmc_env(episode_duration=0.1):
    """Create an MMC environment using the configured physical limits."""
    return MMCEnv(
        episode_duration=episode_duration,
        voltage_ripple_limit=VOLTAGE_RIPPLE_LIMIT,
        circulating_current_limit_pu=CIRCULATING_CURRENT_LIMIT_PU,
    )


def balanced_three_phase_reference(time):
    """Generate a balanced sinusoidal three-phase current reference.

    Args:
        time: Simulation time in seconds.

    Returns:
        Three instantaneous phase currents in amperes, ordered a, b, c.
    """
    angular_frequency = 2 * np.pi * REFERENCE_FREQUENCY
    phase_a = REFERENCE_AMPLITUDE * np.sin(angular_frequency * time)
    phase_b = REFERENCE_AMPLITUDE * np.sin(
        angular_frequency * time - 2 * np.pi / 3
    )
    phase_c = REFERENCE_AMPLITUDE * np.sin(
        angular_frequency * time + 2 * np.pi / 3
    )
    return [phase_a, phase_b, phase_c]


def save_trained_network(trainer):
    """Save the trained actor, critics, and training configuration.

    Args:
        trainer: PPO-EAL trainer containing the trained networks.

    Returns:
        Path to the timestamped model file.
    """
    models_directory = Path("models")
    models_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = models_directory / f"ppo_eal_mmc_{timestamp}.pt"

    torch.save(
        {
            "timestamp": timestamp,
            "actor": trainer.actor.state_dict(),
            "critics": trainer.critics.state_dict(),
            "actor_optimizer": trainer.actor_optimizer.state_dict(),
            "lambdas": trainer.lagrange_manager.lambdas,
            "previous_costs": trainer.lagrange_manager.prev_j_costs,
            "reference_amplitude": REFERENCE_AMPLITUDE,
            "reference_frequency": REFERENCE_FREQUENCY,
            "enabled_costs": enabled_costs(),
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
    validation_env = create_mmc_env(episode_duration=VALIDATION_DURATION)

    validation_trainer = PPOEALTrainer(
        env=validation_env,
        rollout_steps=1,
        ppo_epochs=1,
        minibatch_size=1,
        current_reference=balanced_three_phase_reference,
        device="cpu",
        enabled_costs=enabled_costs(),
    )
    validation_trainer.actor.load_state_dict(checkpoint["actor"])
    validation_trainer.actor.eval()

    observation, _ = validation_env.reset(
        options={"current_reference": balanced_three_phase_reference(0.0)}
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
            action, _, _ = validation_trainer.actor.get_action_and_value(state)
            action_array = action.detach().cpu().numpy()

            simulation_time = validation_env._simulation_time
            validation_env.set_current_reference(
                balanced_three_phase_reference(simulation_time)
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
    training_env = create_mmc_env()
    trainer = PPOEALTrainer(
        env=training_env,
        rollout_steps=ROLLOUT_STEPS,
        ppo_epochs=PPO_EPOCHS,
        minibatch_size=MINI_BATCH_SIZE,
        device=None,
        current_reference=balanced_three_phase_reference,
        enabled_costs=enabled_costs(),
    )
    history = trainer.train(
        episodes=TRAINING_EPISODES,
        checkpoint_dir="checkpoints",
        checkpoint_interval=50,
        log_interval=10,
        rollout_log_interval=100,
        minibatch_log_interval=10,
    )

    model_path = save_trained_network(trainer)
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
