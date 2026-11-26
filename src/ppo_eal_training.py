"""PPO-EAL training loop for the MMC Gymnasium environment."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .MMCEnv import MMCEnv
    from .ppo_eal_networks import (
        FlexibleActor,
        MLPActorBackbone,
        MultiObjectiveRolloutBuffer,
        UnifiedCritics,
    )
except ImportError:
    from MMCEnv import MMCEnv
    from ppo_eal_networks import (
        FlexibleActor,
        MLPActorBackbone,
        MultiObjectiveRolloutBuffer,
        UnifiedCritics,
    )


ACTOR_DEPTH = 5         # Número de camadas ocultas da rede ator.
ACTOR_WIDTH = 256       # Neurônios em cada camada oculta do ator.
ACTOR_LR = 1e-4         # Taxa de aprendizado do otimizador do ator.
CRITIC_DEPTH = 3        # Número de camadas ocultas em cada crítico.
CRITIC_WIDTH = 128      # Neurônios em cada camada oculta dos críticos.
CRITIC_LR = 1e-3        # Taxa de aprendizado dos otimizadores dos críticos.
LAMBDA_INIT = 0.0       # Valor inicial dos multiplicadores de Lagrange.
LAMBDA_LR = 1e-2        # Taxa de aprendizado da atualização dual dos multiplicadores.
MOMENTUM_KD = 0.1       # Ganho do termo derivativo baseado na variação do custo.
BETA_PENALTY = 1.0      # Peso da penalidade quadrática exata na perda do ator.
TOLERANCE_B1 = 0.1      # Custo médio máximo tolerado para ripple de tensão.
TOLERANCE_B2 = 0.1      # Custo médio máximo tolerado para corrente circulante.
GAMMA = 0.99            # Fator de desconto das recompensas e custos futuros.
GAE_LAMBDA = 0.95       # Suavização usada no cálculo das vantagens GAE.
PPO_CLIP_EPS = 0.2      # Limite de clipping da razão de probabilidades do PPO.
PPO_EPOCHS = 5          # Passagens de otimização sobre cada rollout coletado.
MINI_BATCH_SIZE = 1000  # Número máximo de transições por mini-batch.
ROLLOUT_STEPS = 2000    # Transições coletadas antes de cada atualização PPO.
TOTAL_EPISODES = 1000    # Número total de iterações de coleta e atualização.


class LagrangianMultiplierManager:
    """Update nonnegative constraint multipliers with derivative momentum."""

    def __init__(
        self,
        num_constraints=2,
        init_val=LAMBDA_INIT,
        lr=LAMBDA_LR,
        kd=MOMENTUM_KD,
        tolerances=None,
        enabled_costs=None,
    ):
        """Initialize dual variables and cost history.

        Args:
            num_constraints: Number of constrained costs.
            init_val: Initial value for each Lagrange multiplier.
            lr: Dual learning rate.
            kd: Gain applied to the change in empirical cost.
            tolerances: Allowed mean cost for each constraint.
            enabled_costs: Whether each cost contributes to constrained
                optimization. Defaults to all costs enabled.
        """
        if not isinstance(num_constraints, int) or num_constraints <= 0:
            raise ValueError("num_constraints must be a positive integer")
        if lr < 0 or kd < 0:
            raise ValueError("lr and kd must be non-negative")
        if tolerances is None:
            tolerances = [TOLERANCE_B1, TOLERANCE_B2]
        if len(tolerances) != num_constraints:
            raise ValueError("tolerances must match num_constraints")
        if enabled_costs is None:
            enabled_costs = [True] * num_constraints
        if len(enabled_costs) != num_constraints:
            raise ValueError("enabled_costs must match num_constraints")

        self.num_constraints = num_constraints
        self.enabled_costs = torch.as_tensor(enabled_costs, dtype=torch.bool)
        self.lr = float(lr)
        self.kd = float(kd)
        self.tolerances = torch.as_tensor(tolerances, dtype=torch.float32)
        self.lambdas = torch.full(
            (num_constraints,), float(init_val), dtype=torch.float32
        ) * self.enabled_costs
        self.prev_j_costs = torch.zeros(num_constraints, dtype=torch.float32)

    def update(self, current_j_costs):
        """Apply projected dual ascent using mean costs from the latest rollout.

        Args:
            current_j_costs: Mean observed cost for each constraint.

        Returns:
            Updated multipliers as a list of Python floats.
        """
        current_j_costs = torch.as_tensor(
            current_j_costs, dtype=torch.float32
        ).reshape(-1)
        if current_j_costs.shape != (self.num_constraints,):
            raise ValueError("current_j_costs must match num_constraints")
        if not torch.isfinite(current_j_costs).all():
            raise ValueError("current_j_costs must contain finite values")

        change = current_j_costs - self.prev_j_costs
        update = current_j_costs - self.tolerances + self.kd * change
        self.lambdas = torch.clamp(
            self.lambdas + self.lr * update, min=0.0
        ) * self.enabled_costs
        self.prev_j_costs = current_j_costs.clone()
        return self.lambdas.tolist()


class PPOEALLoss(nn.Module):
    """Compute the clipped PPO-EAL actor loss for reward and two costs."""

    def __init__(
        self,
        clip_eps=PPO_CLIP_EPS,
        beta=BETA_PENALTY,
        enabled_costs=(True, True),
    ):
        """Set policy clipping and exact-penalty strength.

        Args:
            clip_eps: PPO probability-ratio clipping threshold.
            beta: Quadratic exact-penalty coefficient.
            enabled_costs: Whether ripple and circulating-current costs
                contribute to the actor objective.
        """
        super().__init__()
        if clip_eps < 0 or beta < 0:
            raise ValueError("clip_eps and beta must be non-negative")
        if len(enabled_costs) != 2:
            raise ValueError("enabled_costs must contain exactly two values")
        self.clip_eps = float(clip_eps)
        self.beta = float(beta)
        self.enabled_costs = tuple(bool(value) for value in enabled_costs)

    def forward(self, log_probs_new, log_probs_old, advantages, lambdas):
        """Return the minimized actor loss and detached objective metrics.

        Args:
            log_probs_new: Joint log-probabilities under the current policy.
            log_probs_old: Joint log-probabilities stored during collection.
            advantages: Tensor shaped (batch, 3), ordered reward, cost 1, cost 2.
            lambdas: Current multipliers for the two constraints.

        Returns:
            Negative EAL objective and a dictionary of scalar objective terms.
        """
        if advantages.ndim != 2 or advantages.shape[-1] != 3:
            raise ValueError("advantages must have shape (batch, 3)")
        if log_probs_new.shape != log_probs_old.shape:
            raise ValueError("new and old log-probabilities must have equal shape")
        if log_probs_new.ndim != 1 or log_probs_new.shape[0] != advantages.shape[0]:
            raise ValueError("log-probabilities must match the advantage batch")

        ratios = torch.exp(log_probs_new - log_probs_old)
        clipped_ratios = torch.clamp(
            ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps
        )
        reward_advantage = advantages[:, 0]
        cost_advantages = advantages[:, 1:]
        reward_objective = torch.minimum(
            ratios * reward_advantage,
            clipped_ratios * reward_advantage,
        ).mean()
        cost_objectives = torch.maximum(
            ratios.unsqueeze(-1) * cost_advantages,
            clipped_ratios.unsqueeze(-1) * cost_advantages,
        ).mean(dim=0)
        enabled_mask = torch.as_tensor(
            self.enabled_costs, dtype=ratios.dtype, device=ratios.device
        )
        active_cost_objectives = cost_objectives * enabled_mask
        multiplier_tensor = torch.as_tensor(
            lambdas, dtype=ratios.dtype, device=ratios.device
        ).reshape(-1)
        if multiplier_tensor.shape != (2,):
            raise ValueError("lambdas must contain exactly two values")

        penalties = F.relu(active_cost_objectives).square()
        objective = (
            reward_objective
            - torch.dot(multiplier_tensor, active_cost_objectives)
            - (self.beta / 2.0) * penalties.sum()
        )
        metrics = {
            "reward_objective": reward_objective.detach(),
            "cost_1_objective": cost_objectives[0].detach(),
            "cost_2_objective": cost_objectives[1].detach(),
        }
        return -objective, metrics


class PPOEALTrainer:
    """Collect MMC rollouts and optimize the PPO-EAL actor and critics."""

    def __init__(
        self,
        env=None,
        rollout_steps=ROLLOUT_STEPS,
        ppo_epochs=PPO_EPOCHS,
        minibatch_size=MINI_BATCH_SIZE,
        actor=None,
        critics=None,
        device=None,
        current_reference=None,
        enabled_costs=(True, True),
    ):
        """Create networks, optimizers, and rollout storage for training.

        Args:
            env: Gymnasium-compatible MMC environment, or ``None`` for MMCEnv.
            rollout_steps: Number of transitions collected per policy update.
            ppo_epochs: Number of optimization passes over each rollout.
            minibatch_size: Maximum transitions in a PPO mini-batch.
            actor: Optional actor instance, useful for custom architectures.
            critics: Optional UnifiedCritics instance.
            device: Torch device name, or ``None`` for automatic selection.
            current_reference: Fixed three-phase reference or a callable
                ``reference(time)`` returning three instantaneous amperes.
            enabled_costs: Whether ripple and circulating-current costs
                constrain training.
        """
        if not isinstance(rollout_steps, int) or rollout_steps <= 0:
            raise ValueError("rollout_steps must be a positive integer")
        if not isinstance(ppo_epochs, int) or ppo_epochs <= 0:
            raise ValueError("ppo_epochs must be a positive integer")
        if not isinstance(minibatch_size, int) or minibatch_size <= 0:
            raise ValueError("minibatch_size must be a positive integer")

        self.env = env if env is not None else MMCEnv()
        self.rollout_steps = rollout_steps
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        self.device = torch.device(
            device if device is not None else (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )
        observation_dim = self.env.observation_space.shape[0]
        num_submodules = self.env.action_space.nvec.size
        self.actor = actor or FlexibleActor(
            num_submodules,
            MLPActorBackbone(
                observation_dim,
                hidden_dims=[ACTOR_WIDTH] * ACTOR_DEPTH,
            ),
        )
        self.critics = critics or UnifiedCritics(
            observation_dim, hidden_dims=[CRITIC_WIDTH] * CRITIC_DEPTH
        )
        self.actor.to(self.device)
        self.critics.to(self.device)

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=ACTOR_LR
        )
        self.critic_optimizers = [
            torch.optim.Adam(critic.parameters(), lr=CRITIC_LR)
            for critic in (
                self.critics.value_reward,
                self.critics.value_ripple_cost,
                self.critics.value_circulating_cost,
            )
        ]
        self.lagrange_manager = LagrangianMultiplierManager(
            enabled_costs=enabled_costs
        )
        self.eal_loss = PPOEALLoss(enabled_costs=enabled_costs)
        self.buffer = MultiObjectiveRolloutBuffer(
            rollout_steps,
            observation_dim,
            num_submodules,
            gamma=GAMMA,
            gae_lambda=GAE_LAMBDA,
        )
        self.current_reference = None
        self.set_current_reference(current_reference)
        self.observation = None
        self._reference_time = 0.0

    def set_current_reference(self, reference):
        """Configure a fixed or time-dependent three-phase current reference.

        Args:
            reference: Finite vector of three amperes, or a callable receiving
                the simulation time in seconds and returning such a vector.
                ``None`` means zero current.

        Returns:
            The configured reference value or callable.
        """
        if reference is not None and not callable(reference):
            reference_array = np.asarray(reference, dtype=float)
            if reference_array.shape != (3,):
                raise ValueError("reference must have shape (3,) or be callable")
            if not np.all(np.isfinite(reference_array)):
                raise ValueError("reference values must be finite")
        self.current_reference = reference
        return reference

    def _reference_at(self, time):
        """Return the instantaneous three-phase reference for a given time."""
        if self.current_reference is None:
            return np.zeros(3, dtype=float)
        if callable(self.current_reference):
            reference = np.asarray(
                self.current_reference(float(time)), dtype=float
            )
            if reference.shape != (3,):
                raise ValueError("reference(time) must return shape (3,)")
            if not np.all(np.isfinite(reference)):
                raise ValueError("reference(time) must contain finite values")
            return reference
        return np.asarray(self.current_reference, dtype=float)

    def _reset_environment(self):
        """Reset the environment and install the reference for time zero."""
        self._reference_time = 0.0
        return self.env.reset(
            options={"current_reference": self._reference_at(0.0)}
        )

    def _critic_values(self, observation):
        """Evaluate all three critics for a single observation."""
        with torch.no_grad():
            values = self.critics(
                torch.as_tensor(
                    observation, dtype=torch.float32, device=self.device
                )
            )
            return torch.stack(values)

    def train_iteration(
        self,
        episode=None,
        total_episodes=None,
        rollout_log_interval=100,
        minibatch_log_interval=10,
    ):
        """Collect one rollout, update dual variables, then optimize networks.

        Args:
            episode: Optional current episode number for progress messages.
            total_episodes: Optional total number of episodes for progress messages.
            rollout_log_interval: Number of rollout steps between progress
                messages. Zero disables rollout progress.
            minibatch_log_interval: Number of mini-batches between progress
                messages. Zero disables mini-batch progress.

        Returns:
            Dictionary of rollout statistics and mean optimization losses.
        """
        if self.observation is None:
            self.observation, _ = self._reset_environment()
        self.buffer.reset()
        rollout_rewards = []
        rollout_costs = []

        episode_label = ""
        if episode is not None:
            episode_label = (
                f"Episódio {episode}/{total_episodes} | "
                if total_episodes is not None
                else f"Episódio {episode} | "
            )

        for rollout_step in range(1, self.rollout_steps + 1):
            state = self.observation
            state_tensor = torch.as_tensor(
                state, dtype=torch.float32, device=self.device
            )
            with torch.no_grad():
                action, log_prob, _ = self.actor.get_action_and_value(
                    state_tensor
                )
                values = torch.stack(self.critics(state_tensor))

            action_array = action.detach().cpu().numpy()
            if hasattr(self.env, "set_current_reference"):
                self.env.set_current_reference(
                    self._reference_at(self._reference_time)
                )
            next_observation, reward, terminated, truncated, info = self.env.step(
                action_array
            )
            self._reference_time = float(info.get("time", self._reference_time))
            done = terminated or truncated
            next_values = self._critic_values(next_observation)
            costs = np.asarray(info["costs"], dtype=np.float32)
            self.buffer.add(
                state,
                action_array,
                log_prob,
                reward,
                costs,
                values,
                done,
                next_values=next_values,
                terminated=terminated,
            )
            rollout_rewards.append(float(reward))
            rollout_costs.append(costs)

            if done:
                self.observation, _ = self._reset_environment()
            else:
                self.observation = next_observation

            if rollout_log_interval > 0 and (
                rollout_step % rollout_log_interval == 0
                or rollout_step == self.rollout_steps
            ):
                print(
                    f"{episode_label}Rollout: {rollout_step}/"
                    f"{self.rollout_steps} transições coletadas",
                    flush=True,
                )

        last_values = self._critic_values(self.observation)
        rollout = self.buffer.compute_gae(
            last_values, last_done=False, device=self.device
        )
        mean_costs = np.mean(rollout_costs, axis=0)
        lambdas = self.lagrange_manager.update(mean_costs)
        loss_totals = {"actor_loss": 0.0, "critic_loss": 0.0}
        update_count = 0

        for epoch_index in range(1, self.ppo_epochs + 1):
            if minibatch_log_interval > 0:
                print(
                    f"{episode_label}PPO epoch {epoch_index}/{self.ppo_epochs}",
                    flush=True,
                )

            minibatch_count = 0
            for batch in self.buffer.iter_minibatches(
                rollout, self.minibatch_size
            ):
                minibatch_count += 1
                _, log_probs_new, _ = self.actor.get_action_and_value(
                    batch["states"], batch["actions"]
                )
                actor_loss, _ = self.eal_loss(
                    log_probs_new,
                    batch["log_probs"],
                    batch["advantages"],
                    lambdas,
                )
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                predicted_values = self.critics(batch["states"])
                critic_losses = [
                    0.5 * F.mse_loss(prediction, batch["returns"][:, index])
                    for index, prediction in enumerate(predicted_values)
                ]
                for optimizer, critic_loss in zip(
                    self.critic_optimizers, critic_losses
                ):
                    optimizer.zero_grad()
                    critic_loss.backward()
                    optimizer.step()

                loss_totals["actor_loss"] += float(actor_loss.detach())
                loss_totals["critic_loss"] += float(
                    torch.stack([loss.detach() for loss in critic_losses]).mean()
                )
                update_count += 1

                if minibatch_log_interval > 0 and (
                    minibatch_count % minibatch_log_interval == 0
                ):
                    print(
                        f"{episode_label}PPO epoch {epoch_index}/"
                        f"{self.ppo_epochs} | Mini-batch {minibatch_count}",
                        flush=True,
                    )

        return {
            "rollout_reward": float(np.mean(rollout_rewards)),
            "mean_cost_1": float(mean_costs[0]),
            "mean_cost_2": float(mean_costs[1]),
            "lambda_1": float(lambdas[0]),
            "lambda_2": float(lambdas[1]),
            "actor_loss": loss_totals["actor_loss"] / update_count,
            "critic_loss": loss_totals["critic_loss"] / update_count,
        }

    def train(
        self,
        episodes=TOTAL_EPISODES,
        checkpoint_dir="checkpoints",
        checkpoint_interval=50,
        log_interval=10,
        rollout_log_interval=100,
        minibatch_log_interval=10,
    ):
        """Run PPO-EAL updates and periodically persist training checkpoints.

        Args:
            episodes: Number of rollout and optimization iterations.
            checkpoint_dir: Directory for checkpoints, or ``None`` to disable.
            checkpoint_interval: Save frequency in training iterations.
            log_interval: Print episode metrics at this frequency; zero disables.
            rollout_log_interval: Number of rollout transitions between logs.
            minibatch_log_interval: Number of mini-batches between logs.

        Returns:
            List of per-iteration metrics.
        """
        if not isinstance(episodes, int) or episodes <= 0:
            raise ValueError("episodes must be a positive integer")
        if checkpoint_interval <= 0 or log_interval < 0:
            raise ValueError("checkpoint_interval must be positive and log_interval non-negative")

        history = []
        for episode in range(1, episodes + 1):
            print(
                f"Episódio {episode}/{episodes} iniciado | "
                f"Rollout = {self.rollout_steps} transições",
                flush=True,
            )
            metrics = self.train_iteration(
                episode=episode,
                total_episodes=episodes,
                rollout_log_interval=rollout_log_interval,
                minibatch_log_interval=minibatch_log_interval,
            )
            history.append(metrics)
            if log_interval and episode % log_interval == 0:
                print(
                    f"Iteração {episode:03d} | Recompensa média: "
                    f"{metrics['rollout_reward']:.4f} | "
                    f"J_C1: {metrics['mean_cost_1']:.4f} | "
                    f"J_C2: {metrics['mean_cost_2']:.4f} | "
                    f"Lambdas: [{metrics['lambda_1']:.3f}, "
                    f"{metrics['lambda_2']:.3f}]",
                    flush=True,
                )
            if (
                checkpoint_dir is not None
                and episode % checkpoint_interval == 0
            ):
                self._save_checkpoint(checkpoint_dir, episode)
                print(
                    f"Checkpoint periódico salvo no episódio {episode}/"
                    f"{episodes}",
                    flush=True,
                )
        return history

    def _save_checkpoint(self, checkpoint_dir, episode):
        """Save network, optimizer, and dual-variable states for an iteration."""
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "episode": episode,
                "actor": self.actor.state_dict(),
                "critics": self.critics.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizers": [
                    optimizer.state_dict()
                    for optimizer in self.critic_optimizers
                ],
                "lambdas": self.lagrange_manager.lambdas,
                "previous_costs": self.lagrange_manager.prev_j_costs,
            },
            checkpoint_path / f"ppo_eal_iteration_{episode:04d}.pt",
        )


def train_ppo_eal_mmc(
    env=None,
    total_episodes=TOTAL_EPISODES,
    rollout_steps=ROLLOUT_STEPS,
    ppo_epochs=PPO_EPOCHS,
    minibatch_size=MINI_BATCH_SIZE,
    checkpoint_dir="checkpoints",
    device=None,
    current_reference=None,
):
    """Build and run the default PPO-EAL trainer for MMC control.

    Args:
        env: Optional Gymnasium-compatible environment.
        total_episodes: Number of rollout and optimization iterations.
        rollout_steps: Transitions collected per iteration.
        ppo_epochs: Optimization passes over each rollout.
        minibatch_size: Maximum transitions per mini-batch.
        checkpoint_dir: Checkpoint destination, or ``None`` to disable saving.
        device: Torch device name, or ``None`` for automatic selection.
        current_reference: Fixed three-phase reference or a callable
            ``reference(time)`` returning three instantaneous amperes.

    Returns:
        Trainer instance and its per-iteration metrics history.
    """
    trainer = PPOEALTrainer(
        env=env,
        rollout_steps=rollout_steps,
        ppo_epochs=ppo_epochs,
        minibatch_size=minibatch_size,
        device=device,
        current_reference=current_reference,
    )
    history = trainer.train(
        episodes=total_episodes, checkpoint_dir=checkpoint_dir
    )
    return trainer, history


if __name__ == "__main__":
    train_ppo_eal_mmc()