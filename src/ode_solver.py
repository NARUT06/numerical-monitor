import numpy as np


def euler_method(f, t0, y0, h, steps):
    """
    Solves dy/dt = f(t, y) using Euler's method.

    Args:
        f: Callable f(t, y)
        t0 (float): Initial time
        y0 (float): Initial value y(t0)
        h (float): Step size (> 0)
        steps (int): Number of steps (>= 1)

    Returns:
        t_values (np.ndarray), y_values (np.ndarray)
    """
    if h <= 0:
        raise ValueError("Step size h must be positive")
    if steps < 1:
        raise ValueError("Number of steps must be at least 1")

    t_values = np.zeros(steps + 1, dtype=float)
    y_values = np.zeros(steps + 1, dtype=float)
    t_values[0] = t0
    y_values[0] = y0

    for i in range(steps):
        t_values[i + 1] = t_values[i] + h
        y_values[i + 1] = y_values[i] + h * f(t_values[i], y_values[i])

    return t_values, y_values


def rk4_method(f, t0, y0, h, steps):
    """
    Solves dy/dt = f(t, y) using the 4th-order Runge-Kutta (RK4) method.

    Args:
        f: Callable f(t, y)
        t0 (float): Initial time
        y0 (float): Initial value y(t0)
        h (float): Step size (> 0)
        steps (int): Number of steps (>= 1)

    Returns:
        t_values (np.ndarray), y_values (np.ndarray)
    """
    if h <= 0:
        raise ValueError("Step size h must be positive")
    if steps < 1:
        raise ValueError("Number of steps must be at least 1")

    t_values = np.zeros(steps + 1, dtype=float)
    y_values = np.zeros(steps + 1, dtype=float)
    t_values[0] = t0
    y_values[0] = y0

    for i in range(steps):
        t = t_values[i]
        y = y_values[i]
        k1 = f(t, y)
        k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
        k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
        k4 = f(t + h, y + h * k3)

        t_values[i + 1] = t + h
        y_values[i + 1] = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    return t_values, y_values


if __name__ == "__main__":
    # مثال: نموذج تبريد/استقرار استهلاك السيرفر dP/dt = -0.2 * (P - 100)
    def server_power_ode(t, P):
        return -0.2 * (P - 100.0)

    t_euler, y_euler = euler_method(server_power_ode, t0=0.0, y0=150.0, h=0.5, steps=20)
    t_rk4, y_rk4 = rk4_method(server_power_ode, t0=0.0, y0=150.0, h=0.5, steps=20)

    exact = 100.0 + 50.0 * np.exp(-0.2 * t_rk4)
    print(f"At t={t_rk4[-1]}:")
    print(f"  Exact : {exact[-1]:.6f}")
    print(f"  Euler : {y_euler[-1]:.6f} (error={abs(exact[-1] - y_euler[-1]):.6f})")
    print(f"  RK4   : {y_rk4[-1]:.6f} (error={abs(exact[-1] - y_rk4[-1]):.6f})")
