import csv
import numpy as np

from src.error_analysis import error_report
from src.interpolation import interpolate
from src.least_squares import fit_line
from src.roots import bisection, newton
from src.finite_differences import derivative_from_data, format_rate
from src.integration import trapz, simpson
from src.ode_solver import euler_method, rk4_method


def load_data(path="data/data.csv"):
    t, p = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) >= 2:
                try:
                    t_val = float(row[0])
                    p_val = float(row[1])
                except ValueError:
                    continue
                t.append(t_val)
                p.append(p_val)
    return np.array(t, dtype=float), np.array(p, dtype=float)


def main():
    print("=" * 60)
    print("INTEGRATED NUMERICAL MONITOR (CSC4104)")
    print("=" * 60)

    # A: Data Loading & Error Analysis
    t, p = load_data("data/data.csv")
    print(f"\n[A] Data loaded: {len(t)} points (t from {t[0]} to {t[-1]})")
    # Example error check using first two points
    report = error_report(p[0], p[1])
    print(f"    Sample Error Report (p[0] vs p[1]): {report}")

    # B: Linear Interpolation
    mid_t = float((t[0] + t[-1]) / 2.0)
    val_interp, method = interpolate(t.tolist(), p.tolist(), mid_t)
    print(f"\n[B] {method.capitalize()} at t={mid_t:.2f}: P = {val_interp:.4f} kW")

    # C: Least Squares Linear Regression
    a, b, predicted, residuals, sse = fit_line(t, p)
    print(f"\n[C] Least Squares Fit: P(t) = {a:.4f}*t + {b:.4f} | SSE = {sse:.4f}")

    # D: Root Finding (when trend crosses threshold)
    target = float(np.mean(p))
    f_root = lambda x: a * x + b - target
    df_root = lambda x: a
    if f_root(t[0]) * f_root(t[-1]) < 0:
        r_bis, n_bis = bisection(f_root, float(t[0]), float(t[-1]))
        r_new, n_new = newton(f_root, df_root, mid_t)
        print(f"\n[D] Root for P={target:.2f} kW:")
        print(f"    Bisection: t = {r_bis:.6f} ({n_bis} iters)")
        print(f"    Newton   : t = {r_new:.6f} ({n_new} iters)")
    else:
        print(
            f"\n[D] Skipping root finding (no sign change on [{t[0]}, {t[-1]}] for target={target:.2f})"
        )

    # E: Finite Differences (Rate of Change)
    # Reconstruct uniform grid t = 0..49 using Interpolation (B) for missing points
    t_uniform = np.arange(t[0], t[-1] + 1.0, 1.0)
    p_uniform = np.array(
        [interpolate(t.tolist(), p.tolist(), float(ti))[0] for ti in t_uniform],
        dtype=float,
    )
    dy, methods = derivative_from_data(t_uniform, p_uniform)
    max_idx = int(np.argmax(np.abs(dy)))
    print(f"\n[E] Finite Differences (on uniform grid via Interpolation):")
    print(f"    Initial rate ({methods[0]}): {format_rate(dy[0], 'kW', 'h')}")
    print(
        f"    Max |rate| at t={t_uniform[max_idx]:.2f} ({methods[max_idx]}): "
        f"{format_rate(dy[max_idx], 'kW', 'h')}"
    )

    # F: Numerical Integration (Total Energy)
    e_trapz, unit = trapz(t.tolist(), p.tolist(), x_unit="h", y_unit="kW")
    print(f"\n[F] Numerical Integration:")
    print(f"    Trapezoidal : {e_trapz:.4f} {unit}")
    # Ensure even number of intervals for Simpson
    if (len(t) - 1) % 2 == 0:
        e_simp, _ = simpson(t.tolist(), p.tolist(), x_unit="h", y_unit="kW")
        print(f"    Simpson 1/3 : {e_simp:.4f} {unit}")
    else:
        e_simp, _ = simpson(t[:-1].tolist(), p[:-1].tolist(), x_unit="h", y_unit="kW")
        print(f"    Simpson 1/3 (first {len(t)-1} pts): {e_simp:.4f} {unit}")

    # G: ODE Solver (Server Power Stabilization Model)
    p_eq = float(np.mean(p))
    ode_f = lambda _t, P: -0.2 * (P - p_eq)
    t_e, y_e = euler_method(ode_f, t0=0.0, y0=float(p[0]), h=0.5, steps=20)
    t_r, y_r = rk4_method(ode_f, t0=0.0, y0=float(p[0]), h=0.5, steps=20)
    print(f"\n[G] ODE Solver (dP/dt = -0.2*(P - {p_eq:.2f})) at t={t_r[-1]}:")
    print(f"    Euler : {y_e[-1]:.4f} kW")
    print(f"    RK4   : {y_r[-1]:.4f} kW")

    print("\n" + "=" * 60)
    print("Pipeline completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
