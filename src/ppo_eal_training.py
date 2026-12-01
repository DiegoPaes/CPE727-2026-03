"""PPO-EAL training loop for the MMC Gymnasium environment."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .ppo_eal_networks import (
        FlexibleActor,
        MLPActorBackbone,
        MultiObjectiveRolloutBuffer,
        UnifiedCritics,
    )
except ImportError:
    from ppo_eal_networks import (
        FlexibleActor,
        MLPActorBackbone,
        MultiObjectiveRolloutBuffer,
        UnifiedCritics,
    )


class LagrangianMultiplierManager:
    """Update nonnegative constraint multipliers with derivative momentum."""

    def __init__(
        self,
        num_constraints,
        init_val,
        lr,
        kd,
        tolerances,
        enabled_costs,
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
        if len(tolerances) != num_constraints:
            raise ValueError("tolerances must match num_constraints")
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
        clip_eps,
        beta,
        enabled_costs,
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
        env,
        hyperparameters,
        enabled_costs,
        actor=None,
        critics=None,
        device=None,
        current_reference=None,
    ):
        """Create networks, optimizers, and rollout storage for training.

        Args:
            env: Configured Gymnasium-compatible MMC environment.
            hyperparameters: PPO/network settings defined by the application.
            enabled_costs: Whether the two safety costs constrain training.
            actor: Optional actor instance, useful for custom architectures.
            critics: Optional UnifiedCritics instance.
            device: Torch device name, or ``None`` for automatic selection.
            current_reference: Fixed phase-current reference or a callable
                ``reference(time)`` returning one current per phase.
        """
        required_hyperparameters = {
            "actor_depth",
            "actor_width",
            "actor_learning_rate",
            "actor_activation",
            "critic_depth",
            "critic_width",
            "critic_learning_rate",
            "critic_activation",
            "lambda_initial_value",
            "lambda_learning_rate",
            "lambda_momentum",
            "cost_tolerances",
            "beta_penalty",
            "gamma",
            "gae_lambda",
            "ppo_clip_epsilon",
            "advantage_norm_epsilon",
            "entropy_coefficient",
            "target_kl",
            "rollout_steps",
            "ppo_epochs",
            "minibatch_size",
        }
        missing_hyperparameters = required_hyperparameters - set(
            hyperparameters
        )
        if missing_hyperparameters:
            raise ValueError(
                "Missing PPO hyperparameters: "
                + ", ".join(sorted(missing_hyperparameters))
            )

        rollout_steps = hyperparameters["rollout_steps"]
        ppo_epochs = hyperparameters["ppo_epochs"]
        minibatch_size = hyperparameters["minibatch_size"]
        if not isinstance(rollout_steps, int) or rollout_steps <= 0:
            raise ValueError("rollout_steps must be a positive integer")
        if not isinstance(ppo_epochs, int) or ppo_epochs <= 0:
            raise ValueError("ppo_epochs must be a positive integer")
        if not isinstance(minibatch_size, int) or minibatch_size <= 0:
            raise ValueError("minibatch_size must be a positive integer")
        entropy_coefficient = float(hyperparameters["entropy_coefficient"])
        if not np.isfinite(entropy_coefficient) or entropy_coefficient < 0:
            raise ValueError("entropy_coefficient must be finite and non-negative")
        target_kl = hyperparameters["target_kl"]
        if target_kl is not None:
            target_kl = float(target_kl)
            if not np.isfinite(target_kl) or target_kl <= 0:
                raise ValueError("target_kl must be finite and positive or None")

        self.env = env
        self.num_phases = getattr(self.env, "num_phases", 3)
        self.hyperparameters = dict(hyperparameters)
        self.enabled_costs = tuple(enabled_costs)
        self.rollout_steps = rollout_steps
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        self.entropy_coefficient = entropy_coefficient
        self.target_kl = target_kl
        self.device = torch.device(
            device if device is not None else (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )
        observation_dim = self.env.observation_space.shape[0]
        num_submodules = self.env.action_space.nvec.size
        self.actor = actor if actor is not None else FlexibleActor(
            num_submodules,
            MLPActorBackbone(
                observation_dim,
                hidden_dims=[
                    hyperparameters["actor_width"]
                ] * hyperparameters["actor_depth"],
                activation_fn=hyperparameters["actor_activation"],
            ),
        )
        self.critics = critics if critics is not None else UnifiedCritics(
            observation_dim,
            hidden_dims=[
                hyperparameters["critic_width"]
            ] * hyperparameters["critic_depth"],
            activation_fn=hyperparameters["critic_activation"],
        )
        self.actor.to(self.device)
        self.critics.to(self.device)

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=hyperparameters["actor_learning_rate"],
        )
        self.critic_optimizers = [
            torch.optim.Adam(
                critic.parameters(),
                lr=hyperparameters["critic_learning_rate"],
            )
            for critic in (
                self.critics.value_reward,
                self.critics.value_ripple_cost,
                self.critics.value_circulating_cost,
            )
        ]
        self.lagrange_manager = LagrangianMultiplierManager(
            num_constraints=len(enabled_costs),
            init_val=hyperparameters["lambda_initial_value"],
            lr=hyperparameters["lambda_learning_rate"],
            kd=hyperparameters["lambda_momentum"],
            tolerances=hyperparameters["cost_tolerances"],
            enabled_costs=enabled_costs,
        )
        self.eal_loss = PPOEALLoss(
            clip_eps=hyperparameters["ppo_clip_epsilon"],
            beta=hyperparameters["beta_penalty"],
            enabled_costs=enabled_costs,
        )
        self.buffer = MultiObjectiveRolloutBuffer(
            rollout_steps,
            observation_dim,
            num_submodules,
            gamma=hyperparameters["gamma"],
            gae_lambda=hyperparameters["gae_lambda"],
        )
        self.current_reference = None
        self.set_current_reference(current_reference)
        self.observation = None
        self._reference_time = 0.0
        self._environment_episode_count = 0
        self._pending_environment_reset = False

    def set_current_reference(self, reference):
        """Configure a fixed or time-dependent phase-current reference.

        Args:
            reference: Finite vector of phase currents, or a callable receiving
                simulation time in seconds and returning such a vector. A
                callable may implement ``reset_episode()`` to update its
                parameters at each environment reset. ``None`` means zero
                current.

        Returns:
            The configured reference value or callable.
        """
        if reference is not None and not callable(reference):
            reference_array = np.asarray(reference, dtype=float)
            if reference_array.shape != (self.num_phases,):
                raise ValueError(
                    f"reference must have shape ({self.num_phases},) or be callable"
                )
            if not np.all(np.isfinite(reference_array)):
                raise ValueError("reference values must be finite")
        self.current_reference = reference
        return reference

    def _reference_at(self, time):
        """Return the instantaneous phase-current reference at a time."""
        if self.current_reference is None:
            return np.zeros(self.num_phases, dtype=float)
        if callable(self.current_reference):
            reference = np.asarray(
                self.current_reference(float(time)), dtype=float
            )
            if reference.shape != (self.num_phases,):
                raise ValueError(
                    f"reference(time) must return shape ({self.num_phases},)"
                )
            if not np.all(np.isfinite(reference)):
                raise ValueError("reference(time) must contain finite values")
            return reference
        return np.asarray(self.current_reference, dtype=float)

    def _reset_environment(self):
        """Reset the environment and install the reference for time zero."""
        self._environment_episode_count += 1
        reference_parameters = None
        if callable(self.current_reference) and hasattr(
            self.current_reference, "reset_episode"
        ):
            reference_parameters = self.current_reference.reset_episode()
        if reference_parameters is not None:
            print(
                f"Episódio de simulação {self._environment_episode_count} | "
                f"Amplitude sorteada: "
                f"{reference_parameters['amplitude']:.3f} A | "
                f"Frequência sorteada: "
                f"{reference_parameters['frequency']:.3f} Hz | "
                f"Fase sorteada: {reference_parameters['phase']:.3f} rad",
                flush=True,
            )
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
        rollout_log_interval,
        minibatch_log_interval,
        episode=None,
        total_episodes=None,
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
        if self.observation is None or self._pending_environment_reset:
            self.observation, _ = self._reset_environment()
            self._pending_environment_reset = False
        self.buffer.reset()
        rollout_rewards = []
        rollout_costs = []

        episode_label = ""
        if episode is not None:
            episode_label = (
                f"Iteração PPO {episode}/{total_episodes} | "
                if total_episodes is not None
                else f"Iteração PPO {episode} | "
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

            if done and rollout_step == self.rollout_steps:
                self._pending_environment_reset = True
            elif done:
                self.observation, _ = self._reset_environment()

        last_values = self._critic_values(self.observation)
        rollout = self.buffer.compute_gae(
            last_values, last_done=False, device=self.device
        )
        rollout["advantages"] = self.buffer.normalize_advantages(
            rollout["advantages"],
            epsilon=self.hyperparameters["advantage_norm_epsilon"],
        )
        for objective_index, objective in enumerate(("r", "c1", "c2")):
            rollout[f"adv_{objective}"] = rollout["advantages"][:, objective_index]
        mean_costs = np.mean(rollout_costs, axis=0)
        lambdas = self.lagrange_manager.update(mean_costs)
        loss_totals = {
            "actor_loss": 0.0,
            "critic_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
        }
        update_count = 0
        metric_count = 0
        kl_early_stopped = False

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
                _, log_probs_new, entropy = self.actor.get_action_and_value(
                    batch["states"], batch["actions"]
                )
                log_ratio = log_probs_new - batch["log_probs"]
                approx_kl = (
                    torch.exp(log_ratio) - 1.0 - log_ratio
                ).mean()
                mean_entropy = entropy.mean()
                loss_totals["approx_kl"] += float(approx_kl.detach())
                loss_totals["entropy"] += float(mean_entropy.detach())
                metric_count += 1
                if (
                    self.target_kl is not None
                    and float(approx_kl.detach()) > self.target_kl
                ):
                    kl_early_stopped = True
                    break

                actor_loss, _ = self.eal_loss(
                    log_probs_new,
                    batch["log_probs"],
                    batch["advantages"],
                    lambdas,
                )
                actor_loss = (
                    actor_loss - self.entropy_coefficient * mean_entropy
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
            if kl_early_stopped:
                break

        return {
            "rollout_reward": float(np.mean(rollout_rewards)),
            "mean_cost_1": float(mean_costs[0]),
            "mean_cost_2": float(mean_costs[1]),
            "lambda_1": float(lambdas[0]),
            "lambda_2": float(lambdas[1]),
            "actor_loss": loss_totals["actor_loss"] / update_count,
            "critic_loss": loss_totals["critic_loss"] / update_count,
            "entropy": loss_totals["entropy"] / metric_count,
            "approx_kl": loss_totals["approx_kl"] / metric_count,
            "kl_early_stopped": kl_early_stopped,
        }

    def train(
        self,
        episodes,
        checkpoint_dir,
        checkpoint_interval,
        log_interval,
        rollout_log_interval,
        minibatch_log_interval,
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
                f"Iteração PPO {episode}/{episodes} iniciada | "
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
                    f"{metrics['lambda_2']:.3f}] | "
                    f"Entropia: {metrics['entropy']:.4f} | "
                    f"KL: {metrics['approx_kl']:.5f} | "
                    f"Parada KL: {metrics['kl_early_stopped']}",
                    flush=True,
                )
            if (
                checkpoint_dir is not None
                and episode % checkpoint_interval == 0
            ):
                self._save_checkpoint(
                    checkpoint_dir,
                    episode,
                    mean_reward=metrics["rollout_reward"],
                )
                print(
                    f"Checkpoint periódico salvo na iteração {episode}/"
                    f"{episodes}",
                    flush=True,
                )
        return history

    def _save_checkpoint(self, checkpoint_dir, episode, mean_reward):
        """Save model state and metrics for a training iteration.

        Args:
            checkpoint_dir: Directory where the checkpoint is written.
            episode: Training iteration represented by the checkpoint.
            mean_reward: Mean reward collected during this iteration's rollout.
        """
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "episode": episode,
                "rollout_reward": mean_reward,
                "num_phases": self.num_phases,
                "include_current_reference_in_observation": (
                    self.env.include_current_reference_in_observation
                ),
                "observation_dim": self.env.observation_space.shape[0],
                "num_submodules": self.env.action_space.nvec.size,
                "ppo_hyperparameters": self.hyperparameters,
                "enabled_costs": self.enabled_costs,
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
    env,
    hyperparameters,
    enabled_costs,
    total_episodes,
    checkpoint_dir,
    checkpoint_interval,
    log_interval,
    rollout_log_interval,
    minibatch_log_interval,
    device,
    current_reference,
):
    """Build and run the default PPO-EAL trainer for MMC control.

    Args:
        env: Configured Gymnasium-compatible environment.
        hyperparameters: PPO/network settings defined by the application.
        enabled_costs: Whether the two safety costs constrain training.
        total_episodes: Number of rollout and optimization iterations.
        checkpoint_dir: Checkpoint destination, or ``None`` to disable saving.
        checkpoint_interval: Save frequency in training iterations.
        log_interval: Episode-metric logging frequency.
        rollout_log_interval: Rollout transition logging frequency.
        minibatch_log_interval: Mini-batch logging frequency.
        device: Torch device name, or ``None`` for automatic selection.
        current_reference: Fixed phase-current reference or a callable
            ``reference(time)`` returning one current per phase.

    Returns:
        Trainer instance and its per-iteration metrics history.
    """
    trainer = PPOEALTrainer(
        env=env,
        hyperparameters=hyperparameters,
        enabled_costs=enabled_costs,
        device=device,
        current_reference=current_reference,
    )
    history = trainer.train(
        episodes=total_episodes,
        checkpoint_dir=checkpoint_dir,
        checkpoint_interval=checkpoint_interval,
        log_interval=log_interval,
        rollout_log_interval=rollout_log_interval,
        minibatch_log_interval=minibatch_log_interval,
    )
    return trainer, history