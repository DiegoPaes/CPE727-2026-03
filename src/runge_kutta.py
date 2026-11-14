def RK4(f, t_0, x_0, h):
    """Four step Runge-Kutta method (RK4)
    Solves first order ODEs
    """
    k_0 = f(t_0, x_0)
    k_1 = f(t_0 + h/2, x_0 + h/2 * k_0)
    k_2 = f(t_0 + h/2, x_0 + h/2 * k_1)
    k_3 = f(t_0 + h, x_0 + h * k_2)

    k = 1/6 * (k_0 + 2.0*k_1 + 2.0*k_2 + k_3)

    t_1 = t_0 + h
    x_1 = x_0 + h * k

    return t_1, x_1