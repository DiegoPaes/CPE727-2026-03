import numpy as np
from runge_kutta import RK4

np.set_printoptions(formatter={"float_kind": "{:.6f}".format})

Vdc = 100.0  # V
C = 1e-3     # F
Rarm = 0.001 # Ohms
Larm = 1e-3  # H
Rf = 0.01    # Ohms
Lf = 1e-2    # H

phases = 3
N = 2 # SMs per arm
Vc0 = Vdc / (2 * N)

switch_states = np.array([0.0 for _ in range(2*N*phases)])     # switch states for each SM in each arm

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


if __name__ == "__main__":
    t_0 = 0.0
    x_0 = x
    h = 1e-6

    switch_states[0] = 1.0  
    switch_states[1] = -1.0
    switch_states[7] = 1.0
    switch_states[8] = -1.0
    switch_states[9] = 1.0
    switch_states[10] = -1.0
    switch_states[11] = -1.0
    

    # print(f"t_0: {t_0}, x_0: {x_0}")
    t_1, x_1 = RK4(dxdt, t_0, x_0, h)
    print(f"t_1: {t_1}, x_1: {x_1}")