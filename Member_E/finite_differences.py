"""
CSC4104 - Numerical Methods | Member E: finite differences and rate of change
==============================================================================
Question answered by this loop: "How fast is the quantity changing right now?"

Everything is hand-programmed (no scipy.misc.derivative / np.gradient).
NumPy is used only for vector operations on data arrays.

Formulas (step h > 0):
  forward  : f'(x) ~ [f(x+h) - f(x)]   / h              error O(h)
  backward : f'(x) ~ [f(x) - f(x-h)]   / h              error O(h)
  central  : f'(x) ~ [f(x+h) - f(x-h)] / (2h)           error O(h^2)
  second   : f''(x)~ [f(x+h) - 2f(x) + f(x-h)] / h^2    error O(h^2)

Two error sources fight each other:
  truncation error  - from cutting the Taylor series; SHRINKS with h
  rounding error    - from subtracting nearly equal numbers; GROWS as h -> 0
  (rounding ~ eps*|f|/h for first derivatives, eps*|f|/h^2 for the second)
"""
import math
import warnings

import numpy as np

EPS = np.finfo(float).eps  # machine epsilon, about 2.22e-16

# h near which truncation error ~ rounding error (rule of thumb, |f|, f'' ~ 1)
H_OPT_FIRST_ORDER = EPS ** (1 / 2)    # forward / backward  (~1.5e-8)
H_OPT_CENTRAL = EPS ** (1 / 3)        # central             (~6.1e-6)
H_OPT_SECOND = EPS ** (1 / 4)         # second derivative   (~1.2e-4)


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------
def _check_h(h):
    """Reject any step that is not a finite, strictly positive real number."""
    if isinstance(h, bool) or not isinstance(h, (int, float, np.integer, np.floating)):
        raise TypeError(f"h must be a real number, got {type(h).__name__}")
    if not math.isfinite(h):
        raise ValueError(f"h must be finite, got {h}")
    if h <= 0:
        raise ValueError(f"h must be strictly positive (h > 0), got {h}")
    return float(h)


def _check_point(f, x):
    if not callable(f):
        raise TypeError("f must be a callable function of one variable")
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"x must be a real number, got {type(x).__name__}")
    if not math.isfinite(x):
        raise ValueError(f"x must be finite, got {x}")
    return float(x)


def _warn_if_absorbed(x, h):
    """x + h == x in floating point means h is below the resolution at x."""
    if x + h == x or x - h == x:
        warnings.warn(
            f"h={h:g} is smaller than the floating-point resolution at x={x:g}: "
            "x+h == x, so the result is pure rounding noise.",
            RuntimeWarning,
            stacklevel=3,
        )


# --------------------------------------------------------------------------
# Derivatives of a function f
# --------------------------------------------------------------------------
def forward_diff(f, x, h):
    """First derivative, forward difference. Truncation error O(h)."""
    x = _check_point(f, x)
    h = _check_h(h)
    _warn_if_absorbed(x, h)
    return (f(x + h) - f(x)) / h


def backward_diff(f, x, h):
    """First derivative, backward difference. Truncation error O(h)."""
    x = _check_point(f, x)
    h = _check_h(h)
    _warn_if_absorbed(x, h)
    return (f(x) - f(x - h)) / h


def central_diff(f, x, h):
    """First derivative, central difference. Truncation error O(h^2)."""
    x = _check_point(f, x)
    h = _check_h(h)
    _warn_if_absorbed(x, h)
    return (f(x + h) - f(x - h)) / (2.0 * h)


def second_derivative(f, x, h):
    """Second derivative, central 3-point formula. Truncation error O(h^2)."""
    x = _check_point(f, x)
    h = _check_h(h)
    _warn_if_absorbed(x, h)
    return (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)


# --------------------------------------------------------------------------
# Derivatives of measured data (the team's csv)
# --------------------------------------------------------------------------
def _check_series(x, y, min_points=3, rtol=1e-6):
    """Validate a uniformly spaced series; return (x, y, h)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be one-dimensional")
    if x.size != y.size:
        raise ValueError(f"x and y must have the same length ({x.size} != {y.size})")
    if x.size < min_points:
        raise ValueError(f"need at least {min_points} points, got {x.size}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must not contain NaN or inf (clean the data first)")
    d = np.diff(x)
    if np.any(d <= 0):
        raise ValueError("x must be strictly increasing (no repeated or reversed values)")
    h = float(d.mean())
    if not np.allclose(d, h, rtol=rtol, atol=0.0):
        raise ValueError(
            "x is not uniformly spaced; these difference formulas assume a constant step h"
        )
    return x, y, _check_h(h)


def derivative_from_data(x, y):
    """
    Rate of change at every data point.
      first point -> forward difference
      interior    -> central difference
      last point  -> backward difference
    Returns (dy_dx, methods) where methods[i] is 'forward'/'central'/'backward'.
    The two end points are only O(h) accurate; the interior is O(h^2).
    """
    x, y, h = _check_series(x, y)
    dy = np.empty_like(y)
    dy[1:-1] = (y[2:] - y[:-2]) / (2.0 * h)
    dy[0] = (y[1] - y[0]) / h
    dy[-1] = (y[-1] - y[-2]) / h
    methods = ["forward"] + ["central"] * (y.size - 2) + ["backward"]
    return dy, methods


def second_derivative_from_data(x, y):
    """Second derivative at interior points; the two end points are NaN."""
    x, y, h = _check_series(x, y)
    d2 = np.full_like(y, np.nan)
    d2[1:-1] = (y[2:] - 2.0 * y[1:-1] + y[:-2]) / (h * h)
    return d2


def format_rate(value, y_unit, x_unit, digits=4):
    """Attach units: format_rate(2.3, '°C', 'h') -> '2.3 °C/h'."""
    return f"{value:.{digits}g} {y_unit}/{x_unit}"


# --------------------------------------------------------------------------
# Effect of h: truncation vs rounding
# --------------------------------------------------------------------------
def _dominant(h, h_opt):
    return "truncation" if h > h_opt else "rounding"


def h_effect_table(f, x, exact_first, exact_second, hs=(1e-1, 1e-5, 1e-12)):
    """
    Error of every formula at three (or more) values of h, against the exact
    derivatives. Each row also says which error source dominates:
      h above the optimum -> truncation, h below it -> rounding.
    """
    rows = []
    for h in hs:
        _check_h(h)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fw = forward_diff(f, x, h)
            bw = backward_diff(f, x, h)
            ce = central_diff(f, x, h)
            sd = second_derivative(f, x, h)
        rows.append(
            {
                "h": h,
                "forward": fw, "forward_err": abs(fw - exact_first),
                "forward_dominant": _dominant(h, H_OPT_FIRST_ORDER),
                "backward": bw, "backward_err": abs(bw - exact_first),
                "central": ce, "central_err": abs(ce - exact_first),
                "central_dominant": _dominant(h, H_OPT_CENTRAL),
                "second": sd, "second_err": abs(sd - exact_second),
                "second_dominant": _dominant(h, H_OPT_SECOND),
            }
        )
    return rows


def error_sweep(f, x, exact_first, exact_second, hs):
    """Errors over many h values (for the log-log plot). Returns a dict of arrays."""
    hs = np.asarray(hs, dtype=float)
    out = {"h": hs, "forward": [], "central": [], "second": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for h in hs:
            out["forward"].append(abs(forward_diff(f, x, h) - exact_first))
            out["central"].append(abs(central_diff(f, x, h) - exact_first))
            out["second"].append(abs(second_derivative(f, x, h) - exact_second))
    for k in ("forward", "central", "second"):
        out[k] = np.array(out[k])
    return out


def observed_order(err_big_h, err_small_h, ratio=2.0):
    """Order p from two errors whose steps differ by `ratio`: p = log_ratio(e1/e2)."""
    if err_small_h <= 0 or err_big_h <= 0:
        raise ValueError("errors must be positive to estimate an order")
    return math.log(err_big_h / err_small_h, ratio)
