"""Gymnasium interface for the configurable-phase full-bridge MMC model.

The module also provides ``ClassicalMMCController``, the classical
controller used as the expert of the imitation pretraining.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

try:
    from . import MMC_equations as solver
except ImportError:
    import MMC_equations as solver


class MMCEnv(gym.Env):
    """Expose the MMC solver as a discrete-action Gymnasium environment.

    The observation is built in this order (optional blocks only when the
    corresponding flag is enabled): AC tracking errors, AC references,
    quadrature AC references, filtered second-harmonic circulating currents,
    upper-arm currents, lower-arm currents, capacitor voltages, and the rank
    of each capacitor voltage inside its arm. Every current uses
    ``current_base``; capacitor voltages use ``voltage_base``.

    Args:
        time_step: Solver integration period in seconds.
        control_substeps: Number of solver steps held for each agent action.
        episode_duration: Maximum simulated time per episode in seconds.
        current_base: Current base used to normalize observations and reward.
        current_reference: Initial instantaneous phase-current references in
            amperes, ordered by phase index.
        include_current_reference_in_observation: Whether to include the
            reference itself in the observation, in addition to tracking error.
        include_reference_quadrature_in_observation: Whether to include the
            reference shifted by +90 degrees (``A*cos`` for an ``A*sin``
            reference). Together with the reference it gives the agent the
            amplitude and the direction of the reference.
        include_arm_currents_in_observation: Whether to include the upper and
            lower arm currents. Their signs decide whether an inserted
            submodule charges or discharges.
        capacitor_voltage_deviation_scale: When ``None``, capacitor voltages
            are observed as ``v_C / voltage_base``. When a positive number is
            given, they are observed as ``(v_C / voltage_base - 1) * scale``,
            which keeps small deviations visible to the network.
        include_capacitor_voltage_ranks_in_observation: Whether to append,
            for every submodule, the rank of its capacitor voltage inside its
            arm, scaled to ``[0, 1]`` (0 is the lowest voltage). This is the
            quantity a sorting algorithm uses to choose which submodules to
            insert.
        initial_capacitor_voltage_spread: Half-width of the uniform relative
            deviation applied to each capacitor at reset. Zero starts every
            capacitor at ``dc_link_voltage / num_submodules_per_arm``.
        initial_arm_voltage_offset: Half-width of a uniform relative offset
            shared by all capacitors of an arm at reset. It starts episodes
            with energy errors in the arms, so the agent also learns to
            recover the stored energy.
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
        include_reference_quadrature_in_observation=False,
        include_arm_currents_in_observation=False,
        capacitor_voltage_deviation_scale=None,
        initial_capacitor_voltage_spread=0.0,
        include_capacitor_voltage_ranks_in_observation=False,
        initial_arm_voltage_offset=0.0,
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
        for flag_name, flag_value in (
            (
                "include_current_reference_in_observation",
                include_current_reference_in_observation,
            ),
            (
                "include_reference_quadrature_in_observation",
                include_reference_quadrature_in_observation,
            ),
            (
                "include_arm_currents_in_observation",
                include_arm_currents_in_observation,
            ),
            (
                "include_capacitor_voltage_ranks_in_observation",
                include_capacitor_voltage_ranks_in_observation,
            ),
        ):
            if not isinstance(flag_value, (bool, np.bool_)):
                raise ValueError(f"{flag_name} must be a boolean")
        if capacitor_voltage_deviation_scale is not None and (
            not np.isfinite(capacitor_voltage_deviation_scale)
            or capacitor_voltage_deviation_scale <= 0
        ):
            raise ValueError(
                "capacitor_voltage_deviation_scale must be positive or None"
            )
        for name, value in (
            ("initial_capacitor_voltage_spread", initial_capacitor_voltage_spread),
            ("initial_arm_voltage_offset", initial_arm_voltage_offset),
        ):
            if not np.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if initial_capacitor_voltage_spread + initial_arm_voltage_offset >= 1:
            raise ValueError(
                "initial_capacitor_voltage_spread + initial_arm_voltage_offset "
                "must be smaller than 1"
            )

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
        self.include_current_reference_in_observation = bool(
            include_current_reference_in_observation
        )
        self.include_reference_quadrature_in_observation = bool(
            include_reference_quadrature_in_observation
        )
        self.include_arm_currents_in_observation = bool(
            include_arm_currents_in_observation
        )
        self.include_capacitor_voltage_ranks_in_observation = bool(
            include_capacitor_voltage_ranks_in_observation
        )
        self.capacitor_voltage_deviation_scale = (
            None
            if capacitor_voltage_deviation_scale is None
            else float(capacitor_voltage_deviation_scale)
        )
        self.initial_capacitor_voltage_spread = float(
            initial_capacitor_voltage_spread
        )
        self.initial_arm_voltage_offset = float(initial_arm_voltage_offset)
        self.voltage_ripple_limit = float(voltage_ripple_limit)
        self.circulating_current_limit_pu = float(circulating_current_limit_pu)
        self._current_reference = np.zeros(self.num_phases, dtype=float)
        self._current_reference_quadrature = np.zeros(
            self.num_phases, dtype=float
        )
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
        phase_components = (
            2
            + int(self.include_current_reference_in_observation)
            + int(self.include_reference_quadrature_in_observation)
            + 2 * int(self.include_arm_currents_in_observation)
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(
                phase_components * self.num_phases
                + self.num_cells
                * (1 + int(self.include_capacitor_voltage_ranks_in_observation)),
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
            options: Optional dictionary. ``current_reference`` and
                ``current_reference_quadrature`` set the references for the
                first step; ``initial_capacitor_voltages`` overrides the
                initial capacitor voltages (volts, one per submodule).

        Returns:
            Initial observation and reset information.
        """
        super().reset(seed=seed)
        options = {} if options is None else options
        self._current_reference = np.zeros(self.num_phases, dtype=float)
        self._current_reference_quadrature = np.zeros(
            self.num_phases, dtype=float
        )
        if "current_reference" in options:
            self.set_current_reference(
                options["current_reference"],
                quadrature=options.get("current_reference_quadrature"),
            )
        initial_voltages = options.get("initial_capacitor_voltages")
        if initial_voltages is None and (
            self.initial_capacitor_voltage_spread > 0
            or self.initial_arm_voltage_offset > 0
        ):
            nominal_voltage = self.dc_link_voltage / self.num_submodules_per_arm
            arm_offsets = np.repeat(
                self.np_random.uniform(
                    -self.initial_arm_voltage_offset,
                    self.initial_arm_voltage_offset,
                    size=2 * self.num_phases,
                ),
                self.num_submodules_per_arm,
            )
            cell_deviations = self.np_random.uniform(
                -self.initial_capacitor_voltage_spread,
                self.initial_capacitor_voltage_spread,
                size=self.num_cells,
            )
            initial_voltages = nominal_voltage * (
                1.0 + arm_offsets + cell_deviations
            )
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
            initial_capacitor_voltages=initial_voltages,
        )
        self._solver_snapshot = solver.snapshot_simulation()
        self._outputs = np.zeros((self.num_phases, 8), dtype=float)
        self._step_count = 0
        self._simulation_time = 0.0
        observation = self._get_observation()
        return observation, {"time": self._simulation_time}

    def set_current_reference(self, reference, quadrature=None):
        """Set the instantaneous phase-current reference in amperes.

        Call this before ``step()`` to supply the reference for that control
        step. Use ``reset(options={"current_reference": ...})`` to initialize
        an episode with a nonzero reference.

        Args:
            reference: Finite vector with one current reference per phase.
            quadrature: Optional finite vector with the reference shifted by
                +90 degrees, one value per phase. ``None`` stores zeros.
        """
        reference = self._validated_phase_vector(reference, "reference")
        self._current_reference = reference
        if quadrature is None:
            self._current_reference_quadrature = np.zeros(
                self.num_phases, dtype=float
            )
        else:
            self._current_reference_quadrature = self._validated_phase_vector(
                quadrature, "quadrature"
            )

    def _validated_phase_vector(self, value, name):
        """Return a finite copy shaped as one value per phase.

        Args:
            value: Sequence or array with one value per phase.
            name: Argument name used in error messages.

        Returns:
            Float array shaped (num_phases,).

        Raises:
            ValueError: If the shape is wrong or a value is not finite.
        """
        vector = np.asarray(value, dtype=float)
        if vector.shape != (self.num_phases,):
            raise ValueError(f"{name} must have shape ({self.num_phases},)")
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} values must be finite")
        return vector.copy()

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

    def get_measurements(self):
        """Return the raw signals a controller would measure at this instant.

        Returns:
            Dictionary with capacitor voltages (V, state order), upper, lower,
            load, circulating, and filtered second-harmonic circulating
            currents (A, one per phase), the active current reference and its
            quadrature (A), and the simulation time (s).

        Raises:
            RuntimeError: The environment has not been reset.
        """
        if self._state is None:
            raise RuntimeError("Call reset() before get_measurements()")
        return {
            "capacitor_voltages": self._state[:self.num_cells].copy(),
            "upper_arm_currents": self._outputs[:, 3].copy(),
            "lower_arm_currents": self._outputs[:, 4].copy(),
            "load_currents": self._outputs[:, 2].copy(),
            "circulating_currents": self._outputs[:, 1].copy(),
            "circulating_currents_2h": self._outputs[:, 7].copy(),
            "current_reference": self._current_reference.copy(),
            "current_reference_quadrature": (
                self._current_reference_quadrature.copy()
            ),
            "time": self._simulation_time,
        }

    def _get_observation(self, reference=None, tracking_error=None):
        """Build the normalized state vector in the specified signal order.

        Args:
            reference: Phase-current reference used in the error and in the
                observation, or ``None`` for the stored reference.
            tracking_error: Precomputed reference minus load current, or
                ``None`` to compute it from the latest outputs.

        Returns:
            Float32 observation vector in the order given in the class
            docstring.
        """
        if reference is None:
            reference = self._current_reference
        if tracking_error is None:
            tracking_error = reference - self._outputs[:, 2]

        normalized_error = tracking_error / self.current_base
        normalized_reference = reference / self.current_base
        normalized_quadrature = (
            self._current_reference_quadrature / self.current_base
        )
        normalized_circulating_current = self._outputs[:, 7] / self.current_base
        normalized_capacitor_voltages = (
            self._state[:self.num_cells] / self.voltage_base
        )
        if self.capacitor_voltage_deviation_scale is not None:
            normalized_capacitor_voltages = (
                normalized_capacitor_voltages - 1.0
            ) * self.capacitor_voltage_deviation_scale
        observation_components = [normalized_error]
        if self.include_current_reference_in_observation:
            observation_components.append(normalized_reference)
        if self.include_reference_quadrature_in_observation:
            observation_components.append(normalized_quadrature)
        observation_components.append(normalized_circulating_current)
        if self.include_arm_currents_in_observation:
            observation_components.extend(
                (
                    self._outputs[:, 3] / self.current_base,
                    self._outputs[:, 4] / self.current_base,
                )
            )
        observation_components.append(normalized_capacitor_voltages)
        if self.include_capacitor_voltage_ranks_in_observation:
            observation_components.append(
                self._capacitor_voltage_ranks(self._state[:self.num_cells])
            )
        return np.concatenate(observation_components).astype(np.float32)

    def _capacitor_voltage_ranks(self, capacitor_voltages):
        """Return each capacitor's rank inside its arm, scaled to [0, 1].

        Args:
            capacitor_voltages: Capacitor voltages ordered as in the state
                vector (for each leg, the upper arm and then the lower arm).

        Returns:
            Ranks in the same order: 0 for the lowest voltage of the arm and
            1 for the highest.
        """
        arms = capacitor_voltages.reshape(-1, self.num_submodules_per_arm)
        ranks = np.argsort(np.argsort(arms, axis=1, kind="stable"), axis=1)
        if self.num_submodules_per_arm > 1:
            ranks = ranks / (self.num_submodules_per_arm - 1)
        return ranks.reshape(-1).astype(float)


# ---------------------------------------------------------------------------
# Classical MMC controller used as the expert for imitation pretraining.
#
# The controller reproduces the textbook MMC control chain with the same
# information available in the agent observation, so its decisions can be
# imitated by the actor network:
#
# 1. AC current control: feedforward of the reference plus a fraction of the
#    deadbeat correction, producing the internal voltage ``e* = (v_l - v_u)/2``.
# 2. Energy control: the DC component of the circulating current supplies the
#    AC power; a proportional term corrects the total stored energy of the leg
#    and a fundamental-frequency term (in phase with ``e*``) moves energy
#    between the upper and lower arms.
# 3. Circulating-current control: a fraction of the deadbeat correction sets
#    the sum of the arm voltages ``v_u + v_l``.
# 4. Nearest-level modulation (NLM) per arm and capacitor-voltage sorting: the
#    arm current sign decides whether the lowest or the highest capacitors are
#    inserted.
# ---------------------------------------------------------------------------


class ClassicalMMCController:
    """Compute full-bridge switching states for every MMC submodule.

    The switching states follow the project convention: ``+1`` inserts the
    capacitor directly (S1, S4), ``0`` bypasses it, and ``-1`` inserts it
    inversely (S2, S3).
    """

    def __init__(
        self,
        num_phases,
        num_submodules_per_arm,
        dc_link_voltage,
        arm_resistance,
        arm_inductance,
        filter_resistance,
        filter_inductance,
        control_interval,
        voltage_base=None,
        reference_frequency=60.0,
        current_gain=0.5,
        circulating_gain=0.5,
        energy_gain=150.0,
        balance_gain=300.0,
    ):
        """Store plant parameters and controller gains.

        Args:
            num_phases: Number of phase legs.
            num_submodules_per_arm: Number of submodules in each arm.
            dc_link_voltage: Total DC-link voltage in volts.
            arm_resistance: Arm resistance in ohms.
            arm_inductance: Arm inductance in henries.
            filter_resistance: Load resistance in ohms.
            filter_inductance: Load inductance in henries.
            control_interval: Time between decisions in seconds.
            voltage_base: Nominal capacitor voltage in volts. Defaults to
                ``dc_link_voltage / num_submodules_per_arm``.
            reference_frequency: Frequency used to predict the reference one
                control interval ahead, in hertz.
            current_gain: Fraction of the deadbeat AC-current correction
                applied per decision, in ``(0, 1]``.
            circulating_gain: Fraction of the deadbeat circulating-current
                correction applied per decision, in ``(0, 1]``.
            energy_gain: Circulating DC current added per per-unit error of
                the leg energy, in amperes. The energy error is
                ``mean(v_C**2) / voltage_base**2 - 1``.
            balance_gain: Fundamental circulating current added per per-unit
                energy difference between the upper and lower arms, in
                amperes.

        Raises:
            ValueError: A parameter is outside its physical or valid range.
        """
        if not isinstance(num_phases, (int, np.integer)) or num_phases <= 0:
            raise ValueError("num_phases must be a positive integer")
        if (
            not isinstance(num_submodules_per_arm, (int, np.integer))
            or num_submodules_per_arm <= 0
        ):
            raise ValueError("num_submodules_per_arm must be a positive integer")
        positive_values = {
            "dc_link_voltage": dc_link_voltage,
            "arm_inductance": arm_inductance,
            "filter_inductance": filter_inductance,
            "control_interval": control_interval,
            "reference_frequency": reference_frequency,
        }
        for name, value in positive_values.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive")
        if arm_resistance < 0 or filter_resistance < 0:
            raise ValueError("resistances must be non-negative")
        for name, value in (
            ("current_gain", current_gain),
            ("circulating_gain", circulating_gain),
        ):
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if energy_gain < 0 or balance_gain < 0:
            raise ValueError("energy_gain and balance_gain must be non-negative")

        self.num_phases = int(num_phases)
        self.num_submodules_per_arm = int(num_submodules_per_arm)
        self.dc_link_voltage = float(dc_link_voltage)
        self.arm_resistance = float(arm_resistance)
        self.arm_inductance = float(arm_inductance)
        self.control_interval = float(control_interval)
        self.voltage_base = (
            self.dc_link_voltage / self.num_submodules_per_arm
            if voltage_base is None
            else float(voltage_base)
        )
        self.ac_resistance = self.arm_resistance / 2.0 + float(filter_resistance)
        self.ac_inductance = self.arm_inductance / 2.0 + float(filter_inductance)
        self.current_gain = float(current_gain)
        self.circulating_gain = float(circulating_gain)
        self.energy_gain = float(energy_gain)
        self.balance_gain = float(balance_gain)
        rotation = 2.0 * np.pi * float(reference_frequency) * self.control_interval
        self._cos_rotation = float(np.cos(rotation))
        self._sin_rotation = float(np.sin(rotation))

    @classmethod
    def from_env(cls, env, **gains):
        """Build a controller with the electrical parameters of an MMCEnv.

        Args:
            env: Configured ``MMCEnv`` instance.
            **gains: Optional keyword overrides for the controller gains or the
                reference frequency.

        Returns:
            Controller matching the environment plant.
        """
        return cls(
            num_phases=env.num_phases,
            num_submodules_per_arm=env.num_submodules_per_arm,
            dc_link_voltage=env.dc_link_voltage,
            arm_resistance=env.arm_resistance,
            arm_inductance=env.arm_inductance,
            filter_resistance=env.filter_resistance,
            filter_inductance=env.filter_inductance,
            control_interval=env.control_interval,
            voltage_base=env.voltage_base,
            **gains,
        )

    def compute_switching_states(self, measurements):
        """Return one switching state in ``{-1, 0, +1}`` per submodule.

        Args:
            measurements: Dictionary returned by ``MMCEnv.get_measurements()``.

        Returns:
            Integer array ordered as the environment action vector.
        """
        num_submodules = self.num_submodules_per_arm
        capacitor_voltages = np.asarray(
            measurements["capacitor_voltages"], dtype=float
        )
        states = np.zeros(capacitor_voltages.shape[0], dtype=np.int64)
        for leg in range(self.num_phases):
            upper_slice = slice(
                leg * 2 * num_submodules, leg * 2 * num_submodules + num_submodules
            )
            lower_slice = slice(
                leg * 2 * num_submodules + num_submodules,
                (leg + 1) * 2 * num_submodules,
            )
            upper_levels, lower_levels = self._arm_levels(
                capacitor_voltages[upper_slice],
                capacitor_voltages[lower_slice],
                float(measurements["load_currents"][leg]),
                float(measurements["circulating_currents"][leg]),
                float(measurements["current_reference"][leg]),
                float(measurements["current_reference_quadrature"][leg]),
            )
            states[upper_slice] = self._sorted_states(
                capacitor_voltages[upper_slice],
                upper_levels,
                float(measurements["upper_arm_currents"][leg]),
            )
            states[lower_slice] = self._sorted_states(
                capacitor_voltages[lower_slice],
                lower_levels,
                float(measurements["lower_arm_currents"][leg]),
            )
        return states

    def act(self, measurements):
        """Return the MultiDiscrete action (state + 1) for the environment.

        Args:
            measurements: Dictionary returned by ``MMCEnv.get_measurements``.

        Returns:
            Integer array with one action index in ``{0, 1, 2}`` per
            submodule.
        """
        return self.compute_switching_states(measurements) + 1

    def _arm_levels(
        self,
        upper_voltages,
        lower_voltages,
        load_current,
        circulating_current,
        reference,
        reference_quadrature,
    ):
        """Return the signed number of inserted submodules in each arm.

        Args:
            upper_voltages: Capacitor voltages of the upper arm in volts.
            lower_voltages: Capacitor voltages of the lower arm in volts.
            load_current: Measured AC (load) current in amperes.
            circulating_current: Measured circulating current in amperes.
            reference: AC current reference in amperes.
            reference_quadrature: Reference shifted by +90 degrees, in amperes.

        Returns:
            Tuple ``(upper_levels, lower_levels)`` with the signed number of
            submodules to insert in each arm.
        """
        interval = self.control_interval
        next_reference = (
            reference * self._cos_rotation
            + reference_quadrature * self._sin_rotation
        )
        internal_voltage = (
            self.ac_resistance * 0.5 * (reference + next_reference)
            + self.ac_inductance * (next_reference - reference) / interval
            + self.current_gain
            * self.ac_inductance
            / interval
            * (reference - load_current)
        )

        base_squared = self.voltage_base ** 2
        upper_energy = np.mean(upper_voltages ** 2) / base_squared
        lower_energy = np.mean(lower_voltages ** 2) / base_squared
        energy_error = 0.5 * (upper_energy + lower_energy) - 1.0
        energy_difference = upper_energy - lower_energy
        amplitude_squared = reference ** 2 + reference_quadrature ** 2
        circulating_reference = (
            self.ac_resistance * amplitude_squared / (2.0 * self.dc_link_voltage)
            - self.energy_gain * energy_error
            + self.balance_gain
            * energy_difference
            * internal_voltage
            / (self.dc_link_voltage / 2.0)
        )
        arm_voltage_sum = (
            self.dc_link_voltage
            - 2.0 * self.arm_resistance * circulating_current
            - self.circulating_gain
            * 2.0
            * self.arm_inductance
            / interval
            * (circulating_reference - circulating_current)
        )
        upper_reference = arm_voltage_sum / 2.0 - internal_voltage
        lower_reference = arm_voltage_sum / 2.0 + internal_voltage
        minimum_voltage = 0.1 * self.voltage_base
        upper_levels = self._nearest_level(
            upper_reference, max(np.mean(upper_voltages), minimum_voltage)
        )
        lower_levels = self._nearest_level(
            lower_reference, max(np.mean(lower_voltages), minimum_voltage)
        )
        return upper_levels, lower_levels

    def _nearest_level(self, arm_voltage_reference, mean_capacitor_voltage):
        """Return the signed number of submodules closest to a voltage.

        Args:
            arm_voltage_reference: Desired arm voltage in volts.
            mean_capacitor_voltage: Mean capacitor voltage of the arm in volts.

        Returns:
            Integer between ``-N`` and ``N``.
        """
        levels = int(np.rint(arm_voltage_reference / mean_capacitor_voltage))
        return int(
            np.clip(levels, -self.num_submodules_per_arm, self.num_submodules_per_arm)
        )

    @staticmethod
    def _sorted_states(capacitor_voltages, levels, arm_current):
        """Select the submodules of one arm with capacitor-voltage sorting.

        Args:
            capacitor_voltages: Capacitor voltages of the arm in volts.
            levels: Signed number of submodules to insert.
            arm_current: Arm current in amperes, positive from the positive
                DC pole towards the negative pole.

        Returns:
            Switching states of the arm in ``{-1, 0, +1}``.
        """
        states = np.zeros(capacitor_voltages.shape[0], dtype=np.int64)
        if levels == 0:
            return states
        insertion_sign = 1 if levels > 0 else -1
        count = abs(levels)
        charging = insertion_sign * arm_current >= 0.0
        order = np.argsort(capacitor_voltages, kind="stable")
        selected = order[:count] if charging else order[::-1][:count]
        states[selected] = insertion_sign
        return states
