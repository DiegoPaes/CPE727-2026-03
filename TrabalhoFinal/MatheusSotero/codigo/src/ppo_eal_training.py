"""PPO-EAL training loop for the MMC Gymnasium environment.

The module also implements the imitation pretraining of the actor
(behavior cloning followed by DAgger) and the deterministic evaluation
helpers used to select the trained actor.
"""

import time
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
        set_observation_statistics,
    )
except ImportError:
    from ppo_eal_networks import (
        FlexibleActor,
        MLPActorBackbone,
        MultiObjectiveRolloutBuffer,
        UnifiedCritics,
        set_observation_statistics,
    )


def format_duration(seconds):
    """Format a duration in seconds as hours and minutes.

    Args:
        seconds: Non-negative duration in seconds.

    Returns:
        Text such as ``"3h07min"``.
    """
    total_minutes = int(max(0.0, float(seconds)) // 60)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours}h{minutes:02d}min"


def observation_metadata(env, actor=None):
    """Return the observation-layout settings needed to rebuild an agent.

    Args:
        env: Environment used for training.
        actor: Optional actor; its backbone reveals observation normalization.

    Returns:
        Dictionary with the optional observation flags of ``MMCEnv`` and the
        normalization flag of the actor.
    """
    backbone = getattr(actor, "backbone", None)
    return {
        "include_reference_quadrature_in_observation": bool(
            getattr(env, "include_reference_quadrature_in_observation", False)
        ),
        "include_arm_currents_in_observation": bool(
            getattr(env, "include_arm_currents_in_observation", False)
        ),
        "include_capacitor_voltage_ranks_in_observation": bool(
            getattr(env, "include_capacitor_voltage_ranks_in_observation", False)
        ),
        "capacitor_voltage_deviation_scale": getattr(
            env, "capacitor_voltage_deviation_scale", None
        ),
        "normalize_observations": bool(
            getattr(backbone, "observation_normalizer", None) is not None
        ),
    }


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

        Optional hyperparameters:
            critic_warmup_iterations: Initial iterations in which only the
                critics are trained (default 0).
            cost_advantage_std_floor: Lower bound for the standard deviation
                used to normalize the cost advantages (default 0).
            zero_cost_advantages_without_violation: Whether a cost advantage
                is set to zero when the rollout has no violation of that cost
                (default ``False``).
            weight_decay: Non-negative L2 penalty applied to actor weights
                during PPO optimization (default 0).
            rollout_num_threads: Torch threads used while collecting rollouts,
                or ``None`` to keep the current setting.
            update_num_threads: Torch threads used during the PPO update, or
                ``None`` to keep the current setting.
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
        weight_decay = float(hyperparameters.get("weight_decay", 0.0))
        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        target_kl = hyperparameters["target_kl"]
        if target_kl is not None:
            target_kl = float(target_kl)
            if not np.isfinite(target_kl) or target_kl <= 0:
                raise ValueError("target_kl must be finite and positive or None")
        critic_warmup_iterations = hyperparameters.get(
            "critic_warmup_iterations", 0
        )
        if (
            not isinstance(critic_warmup_iterations, int)
            or critic_warmup_iterations < 0
        ):
            raise ValueError("critic_warmup_iterations must be a non-negative integer")
        cost_advantage_std_floor = float(
            hyperparameters.get("cost_advantage_std_floor", 0.0)
        )
        if not np.isfinite(cost_advantage_std_floor) or cost_advantage_std_floor < 0:
            raise ValueError("cost_advantage_std_floor must be finite and non-negative")

        self.env = env
        self.num_phases = getattr(self.env, "num_phases", 3)
        self.hyperparameters = dict(hyperparameters)
        self.enabled_costs = tuple(enabled_costs)
        self.rollout_steps = rollout_steps
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        self.entropy_coefficient = entropy_coefficient
        self.target_kl = target_kl
        self.critic_warmup_iterations = critic_warmup_iterations
        self.cost_advantage_std_floor = cost_advantage_std_floor
        self.zero_cost_advantages_without_violation = bool(
            hyperparameters.get("zero_cost_advantages_without_violation", False)
        )
        self.rollout_num_threads = self._validated_thread_count(
            hyperparameters.get("rollout_num_threads"), "rollout_num_threads"
        )
        self.update_num_threads = self._validated_thread_count(
            hyperparameters.get("update_num_threads"), "update_num_threads"
        )
        self.completed_iterations = 0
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
            weight_decay=weight_decay,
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

    @staticmethod
    def _validated_thread_count(value, name):
        """Return ``None`` or a positive integer number of torch threads.

        Args:
            value: Configured number of threads, or ``None``.
            name: Hyperparameter name used in error messages.

        Returns:
            The validated number of threads, or ``None``.

        Raises:
            ValueError: If the value is neither ``None`` nor a positive int.
        """
        if value is None:
            return None
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer or None")
        return value

    @staticmethod
    def _set_torch_threads(count):
        """Set the number of intra-op torch threads when a count is given.

        Args:
            count: Number of threads, or ``None`` to keep the current one.
        """
        if count is not None and torch.get_num_threads() != count:
            torch.set_num_threads(count)

    def _reference_quadrature_at(self, time):
        """Return the +90-degree quadrature of the reference at a time.

        A callable reference provides it through an optional
        ``quadrature(time)`` method; otherwise the quadrature is zero.

        Args:
            time: Simulation time in seconds.

        Returns:
            Array with one quadrature current in amperes per phase.

        Raises:
            ValueError: If the reference returns a wrongly shaped array.
        """
        if callable(self.current_reference) and hasattr(
            self.current_reference, "quadrature"
        ):
            quadrature = np.asarray(
                self.current_reference.quadrature(float(time)), dtype=float
            )
            if quadrature.shape != (self.num_phases,):
                raise ValueError(
                    f"reference.quadrature(time) must return shape ({self.num_phases},)"
                )
            return quadrature
        return np.zeros(self.num_phases, dtype=float)

    def _install_reference(self, time):
        """Send the reference (and its quadrature, when used) to the env.

        Args:
            time: Simulation time in seconds at which the reference is taken.
        """
        if not hasattr(self.env, "set_current_reference"):
            return
        reference = self._reference_at(time)
        if getattr(self.env, "include_reference_quadrature_in_observation", False):
            self.env.set_current_reference(
                reference, quadrature=self._reference_quadrature_at(time)
            )
        else:
            self.env.set_current_reference(reference)

    def _reset_environment(self):
        """Reset the environment and install the reference for time zero.

        Returns:
            Tuple ``(observation, info)`` returned by ``env.reset``.
        """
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
        options = {"current_reference": self._reference_at(0.0)}
        if getattr(self.env, "include_reference_quadrature_in_observation", False):
            options["current_reference_quadrature"] = (
                self._reference_quadrature_at(0.0)
            )
        return self.env.reset(options=options)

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
        self._set_torch_threads(self.rollout_num_threads)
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

        cached_values = None
        for rollout_step in range(1, self.rollout_steps + 1):
            state = self.observation
            state_tensor = torch.as_tensor(
                state, dtype=torch.float32, device=self.device
            )
            with torch.no_grad():
                action, log_prob, _ = self.actor.get_action_and_value(
                    state_tensor
                )
                # The critics do not change during collection, so the values
                # of this state were already computed as ``next_values``.
                values = (
                    cached_values
                    if cached_values is not None
                    else torch.stack(self.critics(state_tensor))
                )

            action_array = action.detach().cpu().numpy()
            self._install_reference(self._reference_time)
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
            cached_values = next_values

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
                cached_values = None

        last_values = self._critic_values(self.observation)
        rollout = self.buffer.compute_gae(
            last_values, last_done=False, device=self.device
        )
        rollout["advantages"] = self._normalized_advantages(
            rollout["advantages"]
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
        actor_update_count = 0
        critic_update_count = 0
        metric_count = 0
        kl_early_stopped = False
        actor_warming_up = self.completed_iterations < self.critic_warmup_iterations
        actor_stopped = actor_warming_up
        self._set_torch_threads(self.update_num_threads)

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
                if not actor_stopped:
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
                        # The actor stops for this rollout, the critics keep
                        # fitting the returns for the remaining epochs.
                        kl_early_stopped = True
                        actor_stopped = True
                    else:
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
                        loss_totals["actor_loss"] += float(actor_loss.detach())
                        actor_update_count += 1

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
                loss_totals["critic_loss"] += float(
                    torch.stack([loss.detach() for loss in critic_losses]).mean()
                )
                critic_update_count += 1

                if minibatch_log_interval > 0 and (
                    minibatch_count % minibatch_log_interval == 0
                ):
                    print(
                        f"{episode_label}PPO epoch {epoch_index}/"
                        f"{self.ppo_epochs} | Mini-batch {minibatch_count}",
                        flush=True,
                    )

        if metric_count == 0:
            with torch.no_grad():
                _, log_probs_new, entropy = self.actor.get_action_and_value(
                    rollout["states"], rollout["actions"]
                )
                log_ratio = log_probs_new - rollout["log_probs"]
                loss_totals["approx_kl"] = float(
                    (torch.exp(log_ratio) - 1.0 - log_ratio).mean()
                )
                loss_totals["entropy"] = float(entropy.mean())
            metric_count = 1

        self._set_torch_threads(self.rollout_num_threads)
        self.completed_iterations += 1
        return {
            "rollout_reward": float(np.mean(rollout_rewards)),
            "mean_cost_1": float(mean_costs[0]),
            "mean_cost_2": float(mean_costs[1]),
            "lambda_1": float(lambdas[0]),
            "lambda_2": float(lambdas[1]),
            "actor_loss": (
                loss_totals["actor_loss"] / actor_update_count
                if actor_update_count
                else 0.0
            ),
            "critic_loss": loss_totals["critic_loss"] / critic_update_count,
            "entropy": loss_totals["entropy"] / metric_count,
            "approx_kl": loss_totals["approx_kl"] / metric_count,
            "kl_early_stopped": kl_early_stopped,
            "actor_updates": actor_update_count,
            "critic_updates": critic_update_count,
            "critic_warmup": actor_warming_up,
        }

    def _normalized_advantages(self, advantages):
        """Standardize the reward and cost advantages of a rollout.

        The reward advantages are standardized as in standard PPO. Each cost
        column is standardized with its standard deviation bounded below by
        ``cost_advantage_std_floor``. When
        ``zero_cost_advantages_without_violation`` is enabled, a cost whose
        samples are all zero in the rollout gets zero advantages, so critic
        noise is not amplified into a policy gradient.

        Args:
            advantages: Tensor shaped (rollout, 3) in reward, cost 1, cost 2
                order.

        Returns:
            Tensor with the same shape containing the normalized advantages.
        """
        epsilon = self.hyperparameters["advantage_norm_epsilon"]
        normalized = self.buffer.normalize_advantages(advantages, epsilon=epsilon)
        if self.cost_advantage_std_floor > 0:
            cost_advantages = advantages[:, 1:]
            mean = cost_advantages.mean(dim=0, keepdim=True)
            standard_deviation = cost_advantages.std(
                dim=0, keepdim=True, unbiased=False
            )
            normalized[:, 1:] = (cost_advantages - mean) / torch.clamp(
                standard_deviation, min=self.cost_advantage_std_floor
            )
        if self.zero_cost_advantages_without_violation:
            rollout_costs = self.buffer.costs[:self.buffer.position]
            for cost_index in range(2):
                if not np.any(rollout_costs[:, cost_index] > 0):
                    normalized[:, 1 + cost_index] = 0.0
        return normalized

    def train(
        self,
        episodes,
        checkpoint_dir,
        checkpoint_interval,
        log_interval,
        rollout_log_interval,
        minibatch_log_interval,
        iteration_callback=None,
        time_budget_seconds=None,
        early_stopping_reward_threshold=None,
        early_stopping_cost_threshold=None,
    ):
        """Run PPO-EAL updates and periodically persist training checkpoints.

        Args:
            episodes: Maximum number of rollout and optimization iterations.
            checkpoint_dir: Directory for checkpoints, or ``None`` to disable.
            checkpoint_interval: Save frequency in training iterations.
            log_interval: Print episode metrics at this frequency; zero disables
                logging and early stopping. Early stopping is checked at logged
                iterations when both thresholds below are provided.
            rollout_log_interval: Number of rollout transitions between logs.
            minibatch_log_interval: Number of mini-batches between logs.
            iteration_callback: Optional callable ``callback(iteration,
                metrics, trainer)`` invoked after every iteration, for example
                to evaluate the actor and keep the best one.
            time_budget_seconds: Optional wall-clock budget. When set, training
                stops after the first iteration (callback included) that ends
                with the elapsed time at or above the budget.
            early_stopping_reward_threshold: Optional minimum mean rollout
                reward required to stop. Compared strictly with ``>``.
            early_stopping_cost_threshold: Optional maximum mean rollout cost
                for both costs to stop. Compared strictly with ``<``.
                Both early-stopping thresholds must be set, or both omitted.
        Returns:
            List of per-iteration metrics.
        """
        if not isinstance(episodes, int) or episodes <= 0:
            raise ValueError("episodes must be a positive integer")
        if checkpoint_interval <= 0 or log_interval < 0:
            raise ValueError("checkpoint_interval must be positive and log_interval non-negative")
        if (early_stopping_reward_threshold is None) != (
            early_stopping_cost_threshold is None
        ):
            raise ValueError(
                "both early-stopping thresholds must be set or omitted"
            )
        if early_stopping_reward_threshold is not None:
            early_stopping_reward_threshold = float(
                early_stopping_reward_threshold
            )
            early_stopping_cost_threshold = float(
                early_stopping_cost_threshold
            )
            if (
                not np.isfinite(early_stopping_reward_threshold)
                or not np.isfinite(early_stopping_cost_threshold)
                or early_stopping_cost_threshold < 0
            ):
                raise ValueError(
                    "early-stopping thresholds must be finite and the cost "
                    "threshold must be non-negative"
                )
        if time_budget_seconds is not None:
            time_budget_seconds = float(time_budget_seconds)
            if not np.isfinite(time_budget_seconds) or time_budget_seconds < 0:
                raise ValueError(
                    "time_budget_seconds must be finite and non-negative or None"
                )

        start_time = time.monotonic()
        history = []
        for episode in range(1, episodes + 1):
            if time_budget_seconds is None:
                progress = f"{episode}/{episodes}"
            else:
                progress = (
                    f"{episode} ({format_duration(time.monotonic() - start_time)}"
                    f" de {format_duration(time_budget_seconds)})"
                )
            print(
                f"Iteração PPO {progress} iniciada | "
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
                    f"Parada KL: {metrics['kl_early_stopped']}"
                    + (
                        " | Aquecimento dos críticos"
                        if metrics["critic_warmup"]
                        else ""
                    ),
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
                    f"Checkpoint periódico salvo na iteração {episode}"
                    + ("" if time_budget_seconds is not None else f"/{episodes}"),
                    flush=True,
                )
            if iteration_callback is not None:
                iteration_callback(episode, metrics, self)
            if (
                log_interval
                and early_stopping_reward_threshold is not None
                and episode % log_interval == 0
                and metrics["rollout_reward"] > early_stopping_reward_threshold
                and metrics["mean_cost_1"] < early_stopping_cost_threshold
                and metrics["mean_cost_2"] < early_stopping_cost_threshold
            ):
                print(
                    f"Parada antecipada após a iteração {episode}: "
                    "recompensa e custos dentro dos critérios.",
                    flush=True,
                )
                break
            elapsed = time.monotonic() - start_time
            if time_budget_seconds is not None and elapsed >= time_budget_seconds:
                print(
                    f"Tempo do PPO-EAL esgotado após {episode} iterações "
                    f"({format_duration(elapsed)})",
                    flush=True,
                )
                break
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
                **observation_metadata(self.env, self.actor),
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
    early_stopping_reward_threshold=None,
    early_stopping_cost_threshold=None,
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
        early_stopping_reward_threshold: Optional minimum reward for early
            stopping, compared strictly with ``>``.
        early_stopping_cost_threshold: Optional maximum mean cost for early
            stopping, compared strictly with ``<`` for both costs.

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
        early_stopping_reward_threshold=early_stopping_reward_threshold,
        early_stopping_cost_threshold=early_stopping_cost_threshold,
    )
    return trainer, history


# ---------------------------------------------------------------------------
# Imitation pretraining of the PPO-EAL actor from a classical MMC controller.
#
# The actor is first trained by behavior cloning on transitions labelled by the
# classical controller ``ClassicalMMCController`` of ``MMCEnv.py`` and then
# refined with DAgger: the partially trained actor drives the plant, the
# expert labels the states the actor actually visits, and the actor is
# retrained on the aggregated data. The resulting network is the starting
# point of the PPO-EAL fine-tuning.
#
# All episodes follow the call order used by ``PPOEALTrainer``: the decision at
# time ``t_k`` uses the measurements and the reference stored before the step,
# then the reference for ``t_k`` is installed and the environment advances.
# ---------------------------------------------------------------------------


def reference_and_quadrature(reference, time):
    """Return the reference and its +90-degree quadrature at a time.

    Args:
        reference: Callable ``reference(time)``; it may implement
            ``quadrature(time)``. Without that method the quadrature is zero.
        time: Simulation time in seconds.

    Returns:
        Tuple of NumPy arrays with one value per phase.
    """
    value = np.asarray(reference(float(time)), dtype=float)
    if hasattr(reference, "quadrature"):
        quadrature = np.asarray(reference.quadrature(float(time)), dtype=float)
    else:
        quadrature = np.zeros_like(value)
    return value, quadrature


def greedy_action(actor, observation, device="cpu"):
    """Return the most probable action of the actor for one observation.

    Args:
        actor: ``FlexibleActor`` returning logits shaped (batch, cells, 3).
        observation: Observation vector from ``MMCEnv``.
        device: Torch device of the actor.

    Returns:
        Integer NumPy array with one action index per submodule.
    """
    with torch.no_grad():
        logits = actor(
            torch.as_tensor(observation, dtype=torch.float32, device=device)
        )
    return logits.argmax(dim=-1).squeeze(0).cpu().numpy().astype(np.int64)


def run_episode(
    env,
    expert,
    reference,
    actor=None,
    expert_probability=1.0,
    random_generator=None,
    seed=None,
    device="cpu",
):
    """Run one episode and record observations with expert action labels.

    Args:
        env: ``MMCEnv`` configured with the training observation layout.
        expert: Object with ``act(measurements)`` returning an action.
        reference: Reference callable; ``reset_episode()`` is called when
            available so each episode samples new parameters.
        actor: Optional actor. When given, each step executes the actor's
            greedy action with probability ``1 - expert_probability``.
        expert_probability: Probability of executing the expert action.
        random_generator: NumPy generator used for the mixture draws.
        seed: Optional environment reset seed.
        device: Torch device of the actor.

    Returns:
        Dictionary with ``observations`` (steps, obs_dim), ``labels``
        (steps, cells), ``rewards`` (steps,), ``costs`` (steps, 2), and
        ``metrics`` summarizing the executed trajectory.
    """
    if random_generator is None:
        random_generator = np.random.default_rng()
    if hasattr(reference, "reset_episode"):
        reference.reset_episode()
    initial_reference, initial_quadrature = reference_and_quadrature(
        reference, 0.0
    )
    observation, _ = env.reset(
        seed=seed,
        options={
            "current_reference": initial_reference,
            "current_reference_quadrature": initial_quadrature,
        },
    )
    reference_time = 0.0
    observations = []
    labels = []
    rewards = []
    costs = []
    tracking_errors = []
    ripples = []
    while True:
        label = np.asarray(expert.act(env.get_measurements()), dtype=np.int64)
        if actor is None or random_generator.random() < expert_probability:
            action = label
        else:
            action = greedy_action(actor, observation, device=device)
        value, quadrature = reference_and_quadrature(reference, reference_time)
        env.set_current_reference(value, quadrature=quadrature)
        next_observation, reward, terminated, truncated, info = env.step(action)
        observations.append(observation)
        labels.append(label)
        rewards.append(float(reward))
        costs.append(np.asarray(info["costs"], dtype=np.float32))
        tracking_errors.append(
            info["current_reference"] - info["phase_outputs"][:, 2]
        )
        ripples.append(info["max_voltage_ripple"])
        reference_time = float(info["time"])
        observation = next_observation
        if terminated or truncated:
            break

    tracking_errors = np.asarray(tracking_errors)
    costs = np.asarray(costs, dtype=np.float32)
    metrics = {
        "rms_tracking_error": float(np.sqrt(np.mean(tracking_errors ** 2))),
        "max_voltage_ripple": float(np.max(ripples)),
        "mean_reward": float(np.mean(rewards)),
        "mean_cost_1": float(np.mean(costs[:, 0])),
        "mean_cost_2": float(np.mean(costs[:, 1])),
    }
    return {
        "observations": np.asarray(observations, dtype=np.float32),
        "labels": np.asarray(labels, dtype=np.int64),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "costs": costs,
        "metrics": metrics,
    }


def collect_dataset(
    env,
    expert,
    reference,
    num_episodes,
    actor=None,
    expert_probability=1.0,
    random_generator=None,
    device="cpu",
):
    """Collect several episodes and stack their observations and labels.

    Args:
        env: Training ``MMCEnv``.
        expert: Expert controller.
        reference: Randomized reference callable.
        num_episodes: Number of episodes to run.
        actor: Optional actor for DAgger collection.
        expert_probability: Probability of executing the expert action.
        random_generator: NumPy generator for mixture draws and env seeds.
        device: Torch device of the actor.

    Returns:
        Tuple ``(observations, labels, metrics)`` where ``metrics`` is the
        list of per-episode metric dictionaries.
    """
    if not isinstance(num_episodes, int) or num_episodes <= 0:
        raise ValueError("num_episodes must be a positive integer")
    if random_generator is None:
        random_generator = np.random.default_rng()
    observations = []
    labels = []
    metrics = []
    for _ in range(num_episodes):
        episode = run_episode(
            env,
            expert,
            reference,
            actor=actor,
            expert_probability=expert_probability,
            random_generator=random_generator,
            seed=int(random_generator.integers(0, 2 ** 31 - 1)),
            device=device,
        )
        observations.append(episode["observations"])
        labels.append(episode["labels"])
        metrics.append(episode["metrics"])
    return np.concatenate(observations), np.concatenate(labels), metrics


def train_behavior_cloning(
    actor,
    observations,
    labels,
    epochs,
    batch_size,
    learning_rate,
    weight_decay=0.0,
    label_smoothing=0.0,
    validation_fraction=0.1,
    random_generator=None,
    device="cpu",
    log_function=print,
    num_threads=None,
):
    """Fit the actor logits to the expert labels with cross-entropy.

    Args:
        actor: Policy actor to train in place. Actors implementing
            ``forward_with_reconstruction`` jointly train the action
            classifier and observation decoder.
        observations: Array shaped (samples, obs_dim).
        labels: Integer array shaped (samples, cells) with values 0, 1, 2.
        epochs: Number of passes over the training split.
        batch_size: Mini-batch size.
        learning_rate: Adam learning rate.
        weight_decay: Adam weight decay.
        label_smoothing: Cross-entropy label smoothing in ``[0, 1)``.
        validation_fraction: Fraction of samples held out for validation.
        random_generator: NumPy generator used for the split and shuffling.
        device: Torch device of the actor.
        log_function: Callable receiving progress strings, or ``None``.
        num_threads: Optional number of torch threads used only during this
            batch training; the previous setting is restored afterwards.

    Returns:
        Dictionary with final training loss and validation accuracies.
        Autoencoder actors also report separate classification and
        reconstruction losses; their combined value is ``training_loss``.
    """
    if observations.shape[0] != labels.shape[0]:
        raise ValueError("observations and labels must have the same length")
    if not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    if random_generator is None:
        random_generator = np.random.default_rng()

    sample_count = observations.shape[0]
    permutation = random_generator.permutation(sample_count)
    validation_count = int(round(validation_fraction * sample_count))
    validation_indices = permutation[:validation_count]
    training_indices = permutation[validation_count:]
    if training_indices.size == 0:
        raise ValueError("the training split is empty")

    previous_threads = torch.get_num_threads()
    if num_threads is not None:
        torch.set_num_threads(int(num_threads))
    try:
        return _fit_behavior_cloning(
            actor,
            observations,
            labels,
            training_indices,
            validation_indices,
            epochs,
            batch_size,
            learning_rate,
            weight_decay,
            label_smoothing,
            random_generator,
            device,
            log_function,
        )
    finally:
        torch.set_num_threads(previous_threads)


def _fit_behavior_cloning(
    actor,
    observations,
    labels,
    training_indices,
    validation_indices,
    epochs,
    batch_size,
    learning_rate,
    weight_decay,
    label_smoothing,
    random_generator,
    device,
    log_function,
):
    """Run the cross-entropy epochs of ``train_behavior_cloning``.

    Args:
        actor: Policy actor trained in place; autoencoder actors also optimize
            their decoder's observation reconstruction.
        observations: Array shaped (samples, obs_dim).
        labels: Integer array shaped (samples, cells).
        training_indices: Indices of the training split.
        validation_indices: Indices of the validation split (may be empty).
        epochs: Number of passes over the training split.
        batch_size: Mini-batch size.
        learning_rate: Adam learning rate.
        weight_decay: Adam weight decay.
        label_smoothing: Cross-entropy label smoothing.
        random_generator: NumPy generator used for shuffling.
        device: Torch device of the actor.
        log_function: Callable receiving progress strings, or ``None``.

    Returns:
        Dictionary with final training loss and validation accuracies.
    """
    validation_count = validation_indices.size
    observation_tensor = torch.as_tensor(observations, dtype=torch.float32)
    label_tensor = torch.as_tensor(labels, dtype=torch.int64)
    optimizer = torch.optim.Adam(
        actor.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    actor.train()
    training_loss = float("nan")
    classification_loss = float("nan")
    reconstruction_loss = 0.0
    for epoch in range(1, epochs + 1):
        shuffled = random_generator.permutation(training_indices)
        total_classification_loss = 0.0
        total_reconstruction_loss = 0.0
        total_samples = 0
        for start in range(0, shuffled.size, batch_size):
            batch_indices = torch.as_tensor(shuffled[start:start + batch_size])
            batch_observations = observation_tensor[batch_indices].to(device)
            batch_labels = label_tensor[batch_indices].to(device)
            if hasattr(actor, "forward_with_reconstruction"):
                logits, reconstruction, reconstruction_target = (
                    actor.forward_with_reconstruction(batch_observations)
                )
                batch_reconstruction_loss = F.mse_loss(
                    reconstruction, reconstruction_target
                )
            else:
                logits = actor(batch_observations)
                batch_reconstruction_loss = None
            batch_classification_loss = F.cross_entropy(
                logits.reshape(-1, 3),
                batch_labels.reshape(-1),
                label_smoothing=label_smoothing,
            )
            loss = batch_classification_loss
            if batch_reconstruction_loss is not None:
                loss = loss + batch_reconstruction_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sample_count = batch_indices.numel()
            total_classification_loss += (
                float(batch_classification_loss.detach()) * sample_count
            )
            if batch_reconstruction_loss is not None:
                total_reconstruction_loss += (
                    float(batch_reconstruction_loss.detach()) * sample_count
                )
            total_samples += batch_indices.numel()
        classification_loss = total_classification_loss / total_samples
        reconstruction_loss = total_reconstruction_loss / total_samples
        training_loss = classification_loss + reconstruction_loss
        should_log = epoch == 1 or epoch == epochs or epoch % 5 == 0
        if log_function is not None and should_log:
            message = (
                f"  Imitação | época {epoch}/{epochs} | perda {training_loss:.5f}"
            )
            if hasattr(actor, "forward_with_reconstruction"):
                message += (
                    f" | classificação {classification_loss:.5f}"
                    f" | reconstrução {reconstruction_loss:.5f}"
                )
            log_function(message)

    accuracies = behavior_cloning_accuracy(
        actor,
        observations[validation_indices] if validation_count else observations,
        labels[validation_indices] if validation_count else labels,
        device=device,
    )
    accuracies["training_loss"] = training_loss
    if hasattr(actor, "forward_with_reconstruction"):
        accuracies["classification_loss"] = classification_loss
        accuracies["reconstruction_loss"] = reconstruction_loss
    return accuracies


def behavior_cloning_accuracy(actor, observations, labels, device="cpu"):
    """Measure how often the greedy actor reproduces the expert labels.

    Args:
        actor: Trained actor.
        observations: Array shaped (samples, obs_dim).
        labels: Integer array shaped (samples, cells).
        device: Torch device of the actor.

    Returns:
        Dictionary with the per-submodule accuracy and the fraction of
        samples whose complete action vector matches the expert.
    """
    actor.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, observations.shape[0], 8192):
            batch = torch.as_tensor(
                observations[start:start + 8192],
                dtype=torch.float32,
                device=device,
            )
            predictions.append(actor(batch).argmax(dim=-1).cpu().numpy())
    actor.train()
    predictions = np.concatenate(predictions)
    return {
        "submodule_accuracy": float(np.mean(predictions == labels)),
        "action_accuracy": float(np.mean(np.all(predictions == labels, axis=1))),
    }


def evaluate_policy(env, reference, policy, seed=0):
    """Run one deterministic episode and summarize tracking and constraints.

    Args:
        env: ``MMCEnv`` used for the evaluation.
        reference: Reference callable (``reset_episode`` is not called, so a
            fixed reference is evaluated as given).
        policy: Callable ``policy(observation, env)`` returning an action.
        seed: Environment reset seed.

    Returns:
        Dictionary with tracking error, capacitor-voltage statistics, mean
        costs, and the mean DC component of the circulating current.
    """
    initial_reference, initial_quadrature = reference_and_quadrature(
        reference, 0.0
    )
    observation, _ = env.reset(
        seed=seed,
        options={
            "current_reference": initial_reference,
            "current_reference_quadrature": initial_quadrature,
        },
    )
    reference_time = 0.0
    tracking_errors = []
    capacitor_voltages = []
    circulating_currents = []
    costs = []
    while True:
        action = policy(observation, env)
        value, quadrature = reference_and_quadrature(reference, reference_time)
        env.set_current_reference(value, quadrature=quadrature)
        observation, _, terminated, truncated, info = env.step(action)
        tracking_errors.append(
            info["current_reference"] - info["phase_outputs"][:, 2]
        )
        capacitor_voltages.append(env.get_measurements()["capacitor_voltages"])
        circulating_currents.append(info["phase_outputs"][:, 1])
        costs.append(np.asarray(info["costs"], dtype=float))
        reference_time = float(info["time"])
        if terminated or truncated:
            break

    tracking_errors = np.asarray(tracking_errors)
    capacitor_voltages = np.asarray(capacitor_voltages)
    circulating_currents = np.asarray(circulating_currents)
    costs = np.asarray(costs)
    steady = slice(tracking_errors.shape[0] // 2, tracking_errors.shape[0])
    nominal_voltage = env.voltage_base
    return {
        "rms_tracking_error": float(np.sqrt(np.mean(tracking_errors ** 2))),
        "steady_rms_tracking_error": float(
            np.sqrt(np.mean(tracking_errors[steady] ** 2))
        ),
        "max_voltage_deviation": float(
            np.max(np.abs(capacitor_voltages - nominal_voltage)) / nominal_voltage
        ),
        "steady_max_voltage_deviation": float(
            np.max(np.abs(capacitor_voltages[steady] - nominal_voltage))
            / nominal_voltage
        ),
        "steady_min_voltage": float(np.min(capacitor_voltages[steady])),
        "steady_max_voltage": float(np.max(capacitor_voltages[steady])),
        "steady_mean_voltage": float(np.mean(capacitor_voltages[steady])),
        "steady_mean_circulating_current": float(
            np.mean(circulating_currents[steady])
        ),
        "mean_cost_1": float(np.mean(costs[:, 0])),
        "mean_cost_2": float(np.mean(costs[:, 1])),
    }


def run_imitation_pretraining(
    env,
    expert,
    reference,
    actor,
    settings,
    random_generator=None,
    device="cpu",
    log_function=print,
):
    """Train the actor by behavior cloning followed by DAgger refinement.

    Args:
        env: Training ``MMCEnv``.
        expert: Expert controller.
        reference: Randomized reference callable with ``reset_episode()``.
        actor: Policy actor trained in place; autoencoder actors jointly train
            their action classifier and observation decoder.
        settings: Dictionary with ``expert_episodes``, ``dagger_iterations``,
            ``dagger_episodes``, ``dagger_expert_probability``, ``epochs``,
            ``dagger_epochs``, ``batch_size``, ``learning_rate``,
            ``weight_decay``, ``label_smoothing``, and
            ``validation_fraction``. The optional ``normalizer_min_std``
            bounds the standard deviations used by observation normalizers,
            and the optional ``training_threads`` sets the torch threads of
            the supervised epochs.
        random_generator: NumPy generator for collection and training.
        device: Torch device of the actor.
        log_function: Callable receiving progress strings, or ``None``.

    Returns:
        Tuple ``(history, statistics)``: ``history`` has one metric dictionary
        per training round and ``statistics`` holds the observation ``mean``
        and ``std`` of the expert dataset, already installed in the actor's
        normalizer (when it has one) and reusable for the critics. Autoencoder
        rounds report classification and reconstruction losses separately.
    """
    required = {
        "expert_episodes",
        "dagger_iterations",
        "dagger_episodes",
        "dagger_expert_probability",
        "epochs",
        "dagger_epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "label_smoothing",
        "validation_fraction",
    }
    missing = required - set(settings)
    if missing:
        raise ValueError("Missing imitation settings: " + ", ".join(sorted(missing)))
    if random_generator is None:
        random_generator = np.random.default_rng()

    def log(message):
        """Forward a progress message to ``log_function`` when it is set.

        Args:
            message: Text to log.
        """
        if log_function is not None:
            log_function(message)

    log(
        "Imitação: coletando "
        f"{settings['expert_episodes']} episódios do controlador clássico"
    )
    observations, labels, expert_metrics = collect_dataset(
        env,
        expert,
        reference,
        settings["expert_episodes"],
        random_generator=random_generator,
        device=device,
    )
    statistics = {
        "mean": observations.mean(axis=0).astype(np.float32),
        "std": observations.std(axis=0).astype(np.float32),
    }
    set_observation_statistics(
        [actor],
        statistics["mean"],
        statistics["std"],
        min_std=settings.get("normalizer_min_std", 1e-3),
    )
    log(
        "Imitação: especialista com erro RMS médio de "
        f"{np.mean([m['rms_tracking_error'] for m in expert_metrics]):.3f} A "
        "e desvio máximo médio de "
        f"{100 * np.mean([m['max_voltage_ripple'] for m in expert_metrics]):.2f} %"
    )
    history = []
    metrics = train_behavior_cloning(
        actor,
        observations,
        labels,
        epochs=settings["epochs"],
        batch_size=settings["batch_size"],
        learning_rate=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        label_smoothing=settings["label_smoothing"],
        validation_fraction=settings["validation_fraction"],
        random_generator=random_generator,
        device=device,
        log_function=log_function,
        num_threads=settings.get("training_threads"),
    )
    metrics.update({"round": 0, "samples": int(observations.shape[0])})
    history.append(metrics)
    log(
        "Imitação | rodada 0 | amostras "
        f"{observations.shape[0]} | acerto por SM "
        f"{100 * metrics['submodule_accuracy']:.2f} % | vetor completo "
        f"{100 * metrics['action_accuracy']:.2f} %"
    )

    for dagger_round in range(1, settings["dagger_iterations"] + 1):
        probability = float(settings["dagger_expert_probability"]) * (
            1.0 - (dagger_round - 1) / settings["dagger_iterations"]
        )
        new_observations, new_labels, actor_metrics = collect_dataset(
            env,
            expert,
            reference,
            settings["dagger_episodes"],
            actor=actor,
            expert_probability=probability,
            random_generator=random_generator,
            device=device,
        )
        observations = np.concatenate((observations, new_observations))
        labels = np.concatenate((labels, new_labels))
        metrics = train_behavior_cloning(
            actor,
            observations,
            labels,
            epochs=settings["dagger_epochs"],
            batch_size=settings["batch_size"],
            learning_rate=settings["learning_rate"],
            weight_decay=settings["weight_decay"],
            label_smoothing=settings["label_smoothing"],
            validation_fraction=settings["validation_fraction"],
            random_generator=random_generator,
            device=device,
            log_function=log_function,
            num_threads=settings.get("training_threads"),
        )
        metrics.update(
            {
                "round": dagger_round,
                "samples": int(observations.shape[0]),
                "collection_expert_probability": probability,
                "collection_rms_tracking_error": float(
                    np.mean([m["rms_tracking_error"] for m in actor_metrics])
                ),
                "collection_max_voltage_ripple": float(
                    np.mean([m["max_voltage_ripple"] for m in actor_metrics])
                ),
            }
        )
        history.append(metrics)
        log(
            f"Imitação | DAgger {dagger_round}/{settings['dagger_iterations']} | "
            f"especialista em {100 * probability:.0f} % dos passos | "
            f"erro RMS na coleta {metrics['collection_rms_tracking_error']:.3f} A | "
            f"desvio máximo {100 * metrics['collection_max_voltage_ripple']:.2f} % | "
            f"amostras {observations.shape[0]} | acerto por SM "
            f"{100 * metrics['submodule_accuracy']:.2f} %"
        )
    return history, statistics
