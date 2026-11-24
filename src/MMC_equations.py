import numpy as np
from runge_kutta import RK4
import matplotlib.pyplot as plt
from FPB import FiltroPassaBanda120Hz

np.set_printoptions(formatter={"float_kind": "{:.6f}".format})

Vdc = 8e3  # V
C = 1e-2     # F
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


if __name__ == "__main__":
    t_0 = 0.0
    x_0 = x

    # Global simulation parameters
    dt = 1e-6   # simulation timestep
    fc = 2000  # carrier frequency (Hz)
    T_MAX = 0.1  # maximum simulation time (s)
    FiltroPassaBanda120Hz.Ts = dt
    circulating_current_filters = [FiltroPassaBanda120Hz() for _ in range(phases)]

    # Internal simulation time
    _pwm_step = 0


    def phase_shift_pwm(m):
        """
        Phase-Shifted Unipolar PWM for a Full-Bridge MMC.

        Parameters
        ----------
        m : ndarray
            Phase modulation indices, shape (phases,).

        Returns
        -------
        s : ndarray
            Switching states, shape (phases, 2, N).
            Values: -1, 0 or +1.
        """
        global _pwm_step

        t = _pwm_step * dt
        _pwm_step += 1

        # Upper and lower arm references
        m_upper = (1 - m) / 2
        m_lower = (1 + m) / 2

        # Phase-shifted triangular carriers
        phase_shift = 2 * np.pi * np.arange(N) / N
        phase = 2 * np.pi * fc * t + phase_shift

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
        # Example modulation indices for testing
        r = 0.7778174593052024
        m = np.array([r*np.sin(2*np.pi*60*i*dt),
                      r*np.sin(2*np.pi*60*i*dt - 2*np.pi/3),
                      r*np.sin(2*np.pi*60*i*dt + 2*np.pi/3)])  # Modulation indices for each phase

        # Get switching states from PWM
        switch_states = phase_shift_pwm(m).reshape(-1)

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
