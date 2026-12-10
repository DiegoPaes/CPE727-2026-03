"""Gymnasium interface for the configurable-phase full-bridge MMC model."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

try:
    from . import MMC_equations as solver
except ImportError:
    import MMC_equations as solver


class MMCEnv(gym.Env):
    """Expose the MMC solver as a discrete-action Gymnasium environment.

    Args:
        time_step: Solver integration period in seconds.
        control_substeps: Number of solver steps held for each agent action.
        episode_duration: Maximum simulated time per episode in seconds.
        current_base: Current base used to normalize observations and reward.
        current_reference: Initial instantaneous phase-current references in
            amperes, ordered by phase index.
        include_current_reference_in_observation: Whether to include the
            reference itself in the observation, in addition to tracking error.
        num_phases: Number of phase legs in the MMC model.
        voltage_ripple_limit: Maximum allowed relative capacitor voltage
            deviation from the nominal voltage.
        circulating_current_limit_pu: Maximum allowed absolute filtered
            second-harmonic circulating current in per-unit, using
            ``current_base`` as the current base.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        time_step=1e-6,
        control_substeps=50,
        episode_duration=0.1,
        num_submodules_per_arm=10,
        dc_link_voltage=8e3,
        capacitance=1e2,
        arm_resistance=0.01,
        arm_inductance=1e-6,
        filter_resistance=20.0,
        filter_inductance=20.0e-3,
        current_base=325.0,
        voltage_base=None,
        voltage_ripple_limit=0.01,
        circulating_current_limit_pu=0.05,
        current_reference=None,
        include_current_reference_in_observation=True,
        num_phases=3,
    ):
        """Initialize action/observation spaces and episode parameters."""
        super().__init__()
        if time_step <= 0 or episode_duration <= 0 or current_base <= 0:
            raise ValueError("time_step, episode_duration, and current_base must be positive")
        if not isinstance(control_substeps, (int, np.integer)) or control_substeps <= 0:
            raise ValueError("control_substeps must be a positive integer")
        if not isinstance(num_phases, (int, np.integer)) or num_phases <= 0:
            raise ValueError("num_phases must be a positive integer")
        if voltage_ripple_limit < 0 or circulating_current_limit_pu < 0:
            raise ValueError("Safety limits must be non-negative")

        self.time_step = float(time_step)
        self.control_substeps = int(control_substeps)
        self.control_interval = self.time_step * self.control_substeps
        self.episode_duration = float(episode_duration)
        self.current_base = float(current_base)
        self.num_submodules_per_arm = int(num_submodules_per_arm)
        self.dc_link_voltage = float(dc_link_voltage)
        self.capacitance = float(capacitance)
        self.arm_resistance = float(arm_resistance)
        self.arm_inductance = float(arm_inductance)
        self.filter_resistance = float(filter_resistance)
        self.filter_inductance = float(filter_inductance)
        self.voltage_base = (
            float(dc_link_voltage / num_submodules_per_arm)
            if voltage_base is None
            else float(voltage_base)
        )
        self.num_phases = int(num_phases)
        if not isinstance(
            include_current_reference_in_observation, (bool, np.bool_)
        ):
            raise ValueError(
                "include_current_reference_in_observation must be a boolean"
            )
        self.include_current_reference_in_observation = bool(
            include_current_reference_in_observation
        )
        self.voltage_ripple_limit = float(voltage_ripple_limit)
        self.circulating_current_limit_pu = float(circulating_current_limit_pu)
        self._current_reference = np.zeros(self.num_phases, dtype=float)
        if current_reference is not None:
            self.set_current_reference(current_reference)
        if (
            self.num_submodules_per_arm <= 0
            or self.dc_link_voltage <= 0
            or self.capacitance <= 0
            or self.arm_resistance < 0
            or self.arm_inductance <= 0
            or self.filter_resistance < 0
            or self.filter_inductance <= 0
            or self.voltage_base <= 0
        ):
            raise ValueError("Electrical parameters are outside physical bounds")
        self.num_cells = 2 * self.num_submodules_per_arm * self.num_phases
        self.episode_steps = max(
            1,
            int(
                np.ceil(
                    np.nextafter(
                        self.episode_duration / self.control_interval, -np.inf
                    )
                )
            ),
        )
        self.action_space = spaces.MultiDiscrete([3] * self.num_cells)
        observation_components = (
            3 if self.include_current_reference_in_observation else 2
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(
                observation_components * self.num_phases + self.num_cells,
            ),
            dtype=np.float32,
        )
        self._step_count = 0
        self._simulation_time = 0.0
        self._state = None
        self._solver_snapshot = None
        self._outputs = np.zeros((self.num_phases, 8), dtype=float)

    def reset(self, *, seed=None, options=None):
        """Reset the physical solver and return the initial observation.

        Args:
            seed: Optional Gymnasium random seed.
            options: Reserved for future reset configuration.

        Returns:
            Initial observation and reset information.
        """
        super().reset(seed=seed)
        self._current_reference = np.zeros(self.num_phases, dtype=float)
        if options is not None and "current_reference" in options:
            self.set_current_reference(options["current_reference"])
        self._state = solver.reset_simulation(
            self.time_step,
            self.control_substeps,
            num_phases=self.num_phases,
            dc_link_voltage=self.dc_link_voltage,
            capacitance=self.capacitance,
            arm_resistance=self.arm_resistance,
            arm_inductance=self.arm_inductance,
            filter_resistance=self.filter_resistance,
            filter_inductance=self.filter_inductance,
            submodules_per_arm=self.num_submodules_per_arm,
        )
        self._solver_snapshot = solver.snapshot_simulation()
        self._outputs = np.zeros((self.num_phases, 8), dtype=float)
        self._step_count = 0
        self._simulation_time = 0.0
        observation = self._get_observation()
        return observation, {"time": self._simulation_time}

    def set_current_reference(self, reference):
        """Set the instantaneous phase-current reference in amperes.

        Call this before ``step()`` to supply the reference for that control
        step. Use ``reset(options={"current_reference": ...})`` to initialize
        an episode with a nonzero reference.

        Args:
            reference: Finite vector with one current reference per phase.
        """
        reference = np.asarray(reference, dtype=float)
        if reference.shape != (self.num_phases,):
            raise ValueError(
            f"reference must have shape ({self.num_phases},)"
            )
        if not np.all(np.isfinite(reference)):
            raise ValueError("reference values must be finite")
        self._current_reference = reference.copy()

    def step(self, action):
        """Hold an action across the control interval and sample at its end.

        Args:
            action: MultiDiscrete action with one index per submodule.

        Returns:
            Observation, reward, terminated, truncated, and diagnostic info.
        """
        if self._state is None:
            raise RuntimeError("Call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError("action must be a valid MultiDiscrete action")

        solver.restore_simulation(self._solver_snapshot)
        switching_commands = np.asarray(action, dtype=np.int64) - 1
        reference = self._current_reference.copy()
        for substep in range(self.control_substeps):
            commands = switching_commands if substep == 0 else None
            self._simulation_time, self._state, self._outputs = solver.step_simulation(
                commands,
                sample_outputs=(substep == self.control_substeps - 1),
            )
        self._solver_snapshot = solver.snapshot_simulation()
        self._step_count += 1

        load_currents = self._outputs[:, 2]
        tracking_error = reference - load_currents
        reward = -float(np.mean((tracking_error / self.current_base) ** 2))

        capacitor_voltages = self._state[:self.num_cells]
        voltage_ripple = float(
            np.max(
                np.abs(capacitor_voltages - self.voltage_base)
                / self.voltage_base
            )
        )
        max_circulating_current_2h = float(
            np.max(np.abs(self._outputs[:, 7]))
        )
        max_circulating_current_2h_pu = (
            max_circulating_current_2h / self.current_base
        )
        if self.voltage_ripple_limit == 0:
            cost_ripple = float(voltage_ripple > 0)
        else:
            cost_ripple = max(
                0.0,
                voltage_ripple / self.voltage_ripple_limit - 1.0,
            )
        if self.circulating_current_limit_pu == 0:
            cost_circulating_current = float(
                max_circulating_current_2h_pu > 0
            )
        else:
            cost_circulating_current = max(
                0.0,
                max_circulating_current_2h_pu
                / self.circulating_current_limit_pu
                - 1.0,
            )

        observation = self._get_observation(reference, tracking_error)
        truncated = self._step_count >= self.episode_steps
        info = {
            "costs": np.array(
                [cost_ripple, cost_circulating_current], dtype=np.float32
            ),
            "cost_voltage_ripple": cost_ripple,
            "cost_circulating_current": cost_circulating_current,
            "max_voltage_ripple": float(voltage_ripple),
            "max_circulating_current_2h": float(max_circulating_current_2h),
            "max_circulating_current_2h_pu": float(
                max_circulating_current_2h_pu
            ),
            "simulation_substeps": self.control_substeps,
            "control_interval": self.control_interval,
            "current_reference": reference.copy(),
            "phase_outputs": self._outputs.copy(),
            "time": self._simulation_time,
        }
        return observation, reward, False, truncated, info

    def _get_observation(self, reference=None, tracking_error=None):
        """Build the normalized state vector in the specified signal order."""
        if reference is None:
            reference = self._current_reference
        if tracking_error is None:
            tracking_error = reference - self._outputs[:, 2]

        normalized_error = tracking_error / self.current_base
        normalized_reference = reference / self.current_base
        normalized_circulating_current = self._outputs[:, 7] / self.current_base
        normalized_capacitor_voltages = (
            self._state[:self.num_cells] / self.voltage_base
        )
        observation_components = [normalized_error]
        if self.include_current_reference_in_observation:
            observation_components.append(normalized_reference)
        observation_components.extend(
            (normalized_circulating_current, normalized_capacitor_voltages)
        )
        return np.concatenate(observation_components).astype(np.float32)