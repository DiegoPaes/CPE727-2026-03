import numpy as np
import matplotlib.pyplot as plt

try:
    from .runge_kutta import RK4
    from .FPB import FiltroPassaBanda120Hz
except ImportError:
    from runge_kutta import RK4
    from FPB import FiltroPassaBanda120Hz

np.set_printoptions(formatter={"float_kind": "{:.6f}".format})

Vdc = 8e3  # V
C = 1e2     # F
Rarm = 0.01 # Ohms
Larm = 1e-6  # H
Rf = 20.0    # Ohms
Lf = Rf*1e-3    # H, FP = 0.936

phases = 3
N = 10 # SMs per arm
Vc0 = Vdc /  N

switch_states = np.array([0.0 for _ in range(2*N*phases)])     # switch states for each SM in each arm
circulating_current_filters = [FiltroPassaBanda120Hz() for _ in range(phases)]

x = np.array([Vc0 for _ in range(2*N*phases)] +     # capacitor voltages
             [0.0 for _ in range(2*phases)])        # circulating currents and load currents
dt = 1e-6
simulation_time = 0.0


def configure_parameters(
    dc_link_voltage=Vdc,
    capacitance=C,
    arm_resistance=Rarm,
    arm_inductance=Larm,
    filter_resistance=Rf,
    filter_inductance=Lf,
    submodules_per_arm=N,
):
    """Configure the electrical parameters and derived capacitor base voltage.

    Args:
        dc_link_voltage: DC-link voltage in volts.
        capacitance: Capacitance of each submodule capacitor.
        arm_resistance: Resistance of each MMC arm.
        arm_inductance: Inductance of each MMC arm.
        filter_resistance: Filter resistance in ohms.
        filter_inductance: Filter inductance in henries.
        submodules_per_arm: Number of submodules in each arm.
    """
    global Vdc, C, Rarm, Larm, Rf, Lf, N, Vc0

    values = (
        dc_link_voltage,
        capacitance,
        arm_resistance,
        arm_inductance,
        filter_resistance,
        filter_inductance,
        submodules_per_arm,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("Electrical parameters must be finite")
    if (
        dc_link_voltage <= 0
        or capacitance <= 0
        or arm_resistance < 0
        or arm_inductance <= 0
        or filter_resistance < 0
        or filter_inductance <= 0
        or submodules_per_arm <= 0
    ):
        raise ValueError("Electrical parameters are outside physical bounds")

    Vdc = float(dc_link_voltage)
    C = float(capacitance)
    Rarm = float(arm_resistance)
    Larm = float(arm_inductance)
    Rf = float(filter_resistance)
    Lf = float(filter_inductance)
    N = int(submodules_per_arm)
    Vc0 = Vdc / N


def dxdt(u, x):
    """Calculates the derivative of the state vector x based on the switch states.
    Args:
        u: The input vector.
        x: The current state vector.
    Returns:
        The derivative of the state vector.
    """
    vgrid = 0
    dx = np.zeros_like(x)
    for leg in range(phases):
        dx[leg*2*N : leg*2*N + N] = switch_states[leg*2*N : leg*2*N + N]/C * (x[2*N*phases + leg] + x[2*N*phases + phases + leg]/2)             # derivative of capacitor voltages in upper arm
        dx[leg*2*N + N : leg*2*N + 2*N] = switch_states[leg*2*N + N : leg*2*N + 2*N]/C * (x[2*N*phases + leg] - x[2*N*phases + phases + leg]/2) # derivative of capacitor voltages in lower arm
        
        vupper = np.sum(switch_states[leg*2*N : leg*2*N + N]*x[leg*2*N : leg*2*N + N]) # voltage across the upper arm
        vlower = np.sum(switch_states[leg*2*N + N : leg*2*N + 2*N]*x[leg*2*N + N : leg*2*N + 2*N]) # voltage across the lower arm

        dx[2*N*phases + leg] = -Rarm/Larm * x[2*N*phases + leg] + 1/(2*Larm) * (Vdc - vlower - vupper) # derivative of circulating current
        dx[2*N*phases + phases + leg] = -(Rarm + 2*Rf)/(Larm + 2*Lf) * x[2*N*phases + phases + leg] + 1/(Larm + 2*Lf) * (vlower - vupper) - 2/(Larm + 2*Lf) * vgrid # derivative of load current
    return dx

def y_out(u, x):
    """Calculates the output vector y based on the state vector x.
    Args:
        u: The input vector.
        x: The current state vector.
    Returns:
        The output vector.
    """
    vgrid = 0
    y = np.zeros(8*phases)
    for leg in range(phases):
        vupper = np.sum(switch_states[leg*2*N : leg*2*N + N]*x[leg*2*N : leg*2*N + N]) # voltage across the upper arm
        vlower = np.sum(switch_states[leg*2*N + N : leg*2*N + 2*N]*x[leg*2*N + N : leg*2*N + 2*N]) # voltage across the lower arm
        
        y[leg*8] = (Larm*vgrid + Lf*(vlower - vupper) +  x[2*N*phases + phases + leg]*(Larm*Rf - Lf*Rarm))/(Larm + 2*Lf) # grid voltage
        y[leg*8 + 1] = x[2*N*phases + leg] # circulating current
        y[leg*8 + 2] = x[2*N*phases + phases + leg] # load current
        y[leg*8 + 3] = x[2*N*phases + leg] + x[2*N*phases + phases + leg]/2 # upper arm current
        y[leg*8 + 4] = x[2*N*phases + leg] - x[2*N*phases + phases + leg]/2 # lower arm current
        y[leg*8 + 5] = vupper # upper arm voltage
        y[leg*8 + 6] = vlower # lower arm voltage
        y[leg*8 + 7] = circulating_current_filters[leg].atualizar(y[leg*8 + 1])
    return y


def reset_simulation(
    time_step=1e-6,
    control_substeps=50,
    num_phases=None,
    dc_link_voltage=Vdc,
    capacitance=C,
    arm_resistance=Rarm,
    arm_inductance=Larm,
    filter_resistance=Rf,
    filter_inductance=Lf,
    submodules_per_arm=N,
    initial_capacitor_voltages=None,
):
    """Reinitialize the solver state, switching commands, and filters.

    Args:
        time_step: Integration period in seconds.
        control_substeps: Solver steps between controller samples.
        num_phases: Number of phase legs, defaulting to the current setting.
        dc_link_voltage: Total DC-link voltage in volts.
        capacitance: Submodule capacitance in farads.
        arm_resistance: Arm resistance in ohms.
        arm_inductance: Arm inductance in henries.
        filter_resistance: Load resistance in ohms.
        filter_inductance: Load inductance in henries.
        submodules_per_arm: Number of submodules in each arm.
        initial_capacitor_voltages: Optional initial voltage of each
            submodule capacitor in volts, ordered as the state vector. When
            omitted, every capacitor starts at ``dc_link_voltage /
            submodules_per_arm``.

    Returns:
        A copy of the initial physical state vector.
    """
    global dt, simulation_time, switch_states, circulating_current_filters, x
    global phases

    if time_step <= 0:
        raise ValueError("time_step must be positive")
    if not isinstance(control_substeps, (int, np.integer)) or control_substeps <= 0:
        raise ValueError("control_substeps must be a positive integer")
    if num_phases is None:
        num_phases = phases
    if not isinstance(num_phases, (int, np.integer)) or num_phases <= 0:
        raise ValueError("num_phases must be a positive integer")

    configure_parameters(
        dc_link_voltage=dc_link_voltage,
        capacitance=capacitance,
        arm_resistance=arm_resistance,
        arm_inductance=arm_inductance,
        filter_resistance=filter_resistance,
        filter_inductance=filter_inductance,
        submodules_per_arm=submodules_per_arm,
    )
    phases = int(num_phases)
    dt = float(time_step)
    simulation_time = 0.0
    switch_states = np.zeros(2 * N * phases)
    FiltroPassaBanda120Hz.Ts = dt * control_substeps
    circulating_current_filters = [
        FiltroPassaBanda120Hz() for _ in range(phases)
    ]
    x = np.array([Vc0 for _ in range(2 * N * phases)] + [0.0 for _ in range(2 * phases)])
    if initial_capacitor_voltages is not None:
        initial_voltages = np.asarray(initial_capacitor_voltages, dtype=float)
        if initial_voltages.shape != (2 * N * phases,):
            raise ValueError(
                "initial_capacitor_voltages must have shape "
                f"({2 * N * phases},)"
            )
        if not np.all(np.isfinite(initial_voltages)):
            raise ValueError("initial_capacitor_voltages must be finite")
        x[:2 * N * phases] = initial_voltages
    return x.copy()


def snapshot_simulation():
    """Capture the global solver state for an independently managed env.

    Returns:
        A snapshot of the integration time, state, switching commands, and
        circulating-current filters.
    """
    return {
        "time_step": dt,
        "simulation_time": simulation_time,
        "num_phases": phases,
        "switch_states": switch_states.copy(),
        "state": x.copy(),
        "filters": circulating_current_filters.copy(),
        "electrical_parameters": {
            "dc_link_voltage": Vdc,
            "capacitance": C,
            "arm_resistance": Rarm,
            "arm_inductance": Larm,
            "filter_resistance": Rf,
            "filter_inductance": Lf,
            "submodules_per_arm": N,
        },
    }


def restore_simulation(snapshot):
    """Restore a previously captured solver state before advancing it.

    Args:
        snapshot: State returned by :func:`snapshot_simulation`.
    """
    global dt, simulation_time, switch_states, circulating_current_filters, x
    global phases

    phases = snapshot["num_phases"]
    electrical_parameters = snapshot.get("electrical_parameters")
    if electrical_parameters is not None:
        configure_parameters(**electrical_parameters)
    dt = snapshot["time_step"]
    simulation_time = snapshot["simulation_time"]
    switch_states = snapshot["switch_states"].copy()
    x = snapshot["state"].copy()
    circulating_current_filters = snapshot["filters"].copy()


def step_simulation(switching_commands=None, sample_outputs=True):
    """Advance the physical model by one integration period.

    Args:
        switching_commands: Optional flat vector of -1, 0, or +1 commands,
            one per submodule. None holds the previously applied command.
        sample_outputs: Whether to calculate and update measurements after
            this integration step. Set False on intermediate control substeps.

    Returns:
        A tuple containing the updated simulation time, state vector, and
        phase outputs shaped as (phases, 8), or None when outputs are not
        sampled.
    """
    global simulation_time, switch_states, x

    if switching_commands is not None:
        commands = np.asarray(switching_commands)
        expected_shape = (2 * N * phases,)
        if commands.shape != expected_shape:
            raise ValueError(
                f"switching_commands must have shape {expected_shape}"
            )
        if not np.all(np.isin(commands, (-1, 0, 1))):
            raise ValueError("switching_commands must contain only -1, 0, or +1")
        switch_states = commands.astype(float, copy=True)

    simulation_time, x = RK4(dxdt, simulation_time, x, dt)
    outputs = None
    if sample_outputs:
        outputs = y_out(None, x).reshape(phases, 8).copy()
    return simulation_time, x.copy(), outputs


if __name__ == "__main__":
    t_0 = 0.0
    x_0 = x

    # Global simulation parameters
    dt = 1e-6   # simulation timestep
    fc = 1000  # carrier frequency (Hz)
    T_MAX = 0.1  # maximum simulation time (s)
    control_substeps = 50
    FiltroPassaBanda120Hz.Ts = dt*control_substeps
    circulating_current_filters = [FiltroPassaBanda120Hz() for _ in range(phases)]

    def phase_shift_pwm(m, sample_time):
        """
        Phase-Shifted Unipolar PWM for a Full-Bridge MMC.

        Parameters
        ----------
        m : ndarray
            Phase modulation indices, shape (phases,).
        sample_time : float
            Physical time of the controller sample in seconds.

        Returns
        -------
        s : ndarray
            Switching states, shape (phases, 2, N).
            Values: -1, 0 or +1.
        """
        # Upper and lower arm references
        m_upper = (1 - m) / 2
        m_lower = (1 + m) / 2

        # Phase-shifted triangular carriers
        phase_shift = 2 * np.pi * np.arange(N) / N
        phase = 2 * np.pi * fc * sample_time + phase_shift

        carrier = 2 * np.arccos(np.cos(phase)) / np.pi - 1

        # Switching states
        s = np.zeros((phases, 2, N), dtype=int)

        # Upper arm
        s[:, 0, :] = (
            (m_upper[:, None] > carrier).astype(int)
            - (-m_upper[:, None] > carrier).astype(int)
        )

        # Lower arm
        s[:, 1, :] = (
            (m_lower[:, None] > carrier).astype(int)
            - (-m_lower[:, None] > carrier).astype(int)
        )

        return s
    
    t_i, x_i = t_0, x_0
    time_values = []
    load_currents = []
    output_voltages = []
    upper_arm_voltages = []
    lower_arm_voltages = []
    circulating_currents = []
    filtered_circulating_currents = []
    total_steps = int(T_MAX/dt)
    progress_interval = max(1, total_steps // 100)

    for i in range(total_steps):
        if i % control_substeps == 0:
            sample_time = i * dt
            r = 0.7778174593052024
            m = np.array(
                [
                    r * np.sin(2 * np.pi * 60 * sample_time),
                    r * np.sin(2 * np.pi * 60 * sample_time - 2 * np.pi / 3),
                    r * np.sin(2 * np.pi * 60 * sample_time + 2 * np.pi / 3),
                ]
            )
            switch_states = phase_shift_pwm(m, sample_time).reshape(-1)

        # Update the state using RK4
        t_i, x_i = RK4(dxdt, t_i, x_i, dt)

        # Extract the load current and voltages for each phase
        phase_outputs = y_out(None, x_i).reshape(phases, 8)
        time_values.append(t_i)
        load_currents.append(phase_outputs[:, 2].copy())
        output_voltages.append(phase_outputs[:, 0].copy())
        circulating_currents.append(phase_outputs[:, 1].copy())
        filtered_circulating_currents.append(phase_outputs[:, 7].copy())
        upper_arm_voltages.append(phase_outputs[:, 5].copy())
        lower_arm_voltages.append(phase_outputs[:, 6].copy())

        completed_steps = i + 1
        if completed_steps % progress_interval == 0 or completed_steps == total_steps:
            progress = completed_steps / total_steps
            bar_length = 40
            filled_length = int(bar_length * progress)
            progress_bar = "=" * filled_length + " " * (bar_length - filled_length)
            print(
                f"\rSimulação: [{progress_bar}] {progress:.0%}",
                end="",
                flush=True,
            )

    print()

    load_currents = np.array(load_currents)
    output_voltages = np.array(output_voltages)
    upper_arm_voltages = np.array(upper_arm_voltages)
    lower_arm_voltages = np.array(lower_arm_voltages)
    circulating_currents = np.array(circulating_currents)
    filtered_circulating_currents = np.array(filtered_circulating_currents)

    _, axes = plt.subplots(phases, 1, sharex=True)
    for phase, axis in enumerate(axes):
        axis.plot(time_values, circulating_currents[:, phase], label="Corrente circulante")
        axis.plot(time_values, filtered_circulating_currents[:, phase], label="Corrente filtrada")
        axis.set_ylabel(f"Fase {phase + 1} (A)")
        axis.grid(True)
        axis.legend()
    axes[-1].set_xlabel("Tempo (s)")
    plt.suptitle("Corrente circulante e componente filtrada por fase")

    plt.figure()
    for phase in range(phases):
        plt.plot(time_values, load_currents[:, phase], label=f"Fase {phase + 1}")
    plt.xlabel("Tempo (s)")
    plt.ylabel("Corrente da carga (A)")
    plt.title("Correntes da carga por fase")
    plt.grid(True)
    plt.legend()

    plt.figure()
    for phase in range(phases):
        plt.plot(time_values, output_voltages[:, phase], label=f"Fase {phase + 1}")
    plt.xlabel("Tempo (s)")
    plt.ylabel("Tensão de saída (V)")
    plt.title("Tensões de saída por fase")
    plt.grid(True)
    plt.legend()

    plt.figure()
    for phase in range(phases):
        plt.plot(time_values, upper_arm_voltages[:, phase], label=f"Fase {phase + 1}")
    plt.xlabel("Tempo (s)")
    plt.ylabel("Tensão do braço superior (V)")
    plt.title("Tensões dos braços superiores por fase")
    plt.grid(True)
    plt.legend()

    plt.figure()
    for phase in range(phases):
        plt.plot(time_values, lower_arm_voltages[:, phase], label=f"Fase {phase + 1}")
    plt.xlabel("Tempo (s)")
    plt.ylabel("Tensão do braço inferior (V)")
    plt.title("Tensões dos braços inferiores por fase")
    plt.grid(True)
    plt.legend()

    plt.show()
