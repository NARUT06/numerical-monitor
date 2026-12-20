"""
Demo + figure generator for Member E.

  python run_demo.py                       -> h study on f(x)=e^x at x=1 (exact known)
  python run_demo.py --csv data.csv --x time_h --y temp_c --xunit h --yunit "°C"
                                           -> rate of change of the team's data
"""

import argparse
import csv
import math

import numpy as np

import src.finite_differences as fd


def load_csv(path, xcol, ycol):
    xs, ys = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                xs.append(float(row[xcol]))
                ys.append(float(row[ycol]))
            except (ValueError, KeyError):
                continue  # skip blank / missing readings (document this in the report)
    return np.array(xs), np.array(ys)


def h_study():
    rows = fd.h_effect_table(math.exp, 1.0, math.e, math.e, hs=(1e-1, 1e-5, 1e-12))
    print("f(x)=e^x at x=1   exact f' = f'' = %.15f" % math.e)
    print(
        f"{'h':>8} | {'forward err':>12} | {'central err':>12} | {'second err':>12} | dominant (fwd/ctr/2nd)"
    )
    for r in rows:
        print(
            f"{r['h']:8.0e} | {r['forward_err']:12.3e} | {r['central_err']:12.3e} | "
            f"{r['second_err']:12.3e} | {r['forward_dominant']}/{r['central_dominant']}/{r['second_dominant']}"
        )
    with open("h_effect_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "h",
                "forward",
                "forward_err",
                "backward",
                "backward_err",
                "central",
                "central_err",
                "second",
                "second_err",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["h"],
                    r["forward"],
                    r["forward_err"],
                    r["backward"],
                    r["backward_err"],
                    r["central"],
                    r["central_err"],
                    r["second"],
                    r["second_err"],
                ]
            )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = np.logspace(-1, -14, 80)
    s = fd.error_sweep(math.exp, 1.0, math.e, math.e, hs)
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
    ax.loglog(hs, s["forward"], label="forward  O(h)")
    ax.loglog(hs, s["central"], label="central  O(h$^2$)")
    ax.loglog(hs, s["second"], label="second derivative")
    for h in (1e-1, 1e-5, 1e-12):
        ax.axvline(h, color="gray", ls=":", lw=0.8)
    ax.invert_xaxis()
    ax.set_xlabel("step h  (decreasing →)")
    ax.set_ylabel("absolute error")
    ax.set_title("Truncation vs rounding error  (f = e$^x$, x = 1)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig("h_error_plot.png")
    print("saved h_error_plot.png, h_effect_table.csv")


def data_rate(path, xcol, ycol, xunit, yunit):
    x, y = load_csv(path, xcol, ycol)
    dy, methods = fd.derivative_from_data(x, y)
    d2 = fd.second_derivative_from_data(x, y)
    i = int(np.argmax(np.abs(dy)))
    print(f"{len(x)} points, step h = {np.diff(x).mean():g} {xunit}")
    print(
        "largest |rate| =",
        fd.format_rate(dy[i], yunit, xunit),
        f"at x = {x[i]:g} ({methods[i]} diff)",
    )
    print("mean rate     =", fd.format_rate(dy.mean(), yunit, xunit))
    print("max |second|  =", f"{np.nanmax(np.abs(d2)):.4g} {yunit}/{xunit}^2")
    print(
        "Note: noise in y is amplified by ~1/h in the derivative; ends are only O(h)."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv")
    p.add_argument("--x")
    p.add_argument("--y")
    p.add_argument("--xunit", default="x")
    p.add_argument("--yunit", default="y")
    a = p.parse_args()
    if a.csv:
        data_rate(a.csv, a.x, a.y, a.xunit, a.yunit)
    else:
        h_study()
