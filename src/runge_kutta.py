def RK4(f, u_0, x_0, h):
    """Four step Runge-Kutta method (RK4)
    Solves first order ODEs
    """
    k_0 = f(u_0, x_0)
    k_1 = f(u_0 + h/2, x_0 + h/2 * k_0)
    k_2 = f(u_0 + h/2, x_0 + h/2 * k_1)
    k_3 = f(u_0 + h, x_0 + h * k_2)

    k = 1/6 * (k_0 + 2.0*k_1 + 2.0*k_2 + k_3)
    #print(k_0, k_1, k_2, k_3)

    u_1 = u_0 + h
    x_1 = x_0 + h * k

    return u_1, x_1