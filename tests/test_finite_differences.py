"""pytest suite for Member E. Run:  pytest -v"""
import math
import warnings

import numpy as np
import pytest

from src.finite_differences import (
    backward_diff, central_diff, forward_diff, second_derivative,
    derivative_from_data, second_derivative_from_data, h_effect_table,
    observed_order, format_rate,
)


def cube(x):
    return x ** 3


# ---------- Case 1: valid case, checked against the HAND solution ----------
# f(x)=x^3 at x=2, h=0.1  (exact f'=12, f''=12)
#   forward  = (2.1^3 - 8)/0.1            = (9.261-8)/0.1        = 12.61
#   backward = (8 - 1.9^3)/0.1            = (8-6.859)/0.1        = 11.41
#   central  = (9.261-6.859)/0.2          = 12.01
#   second   = (9.261 - 16 + 6.859)/0.01  = 12.0
def test_valid_matches_hand_solution():
    assert forward_diff(cube, 2.0, 0.1) == pytest.approx(12.61, abs=1e-9)
    assert backward_diff(cube, 2.0, 0.1) == pytest.approx(11.41, abs=1e-9)
    assert central_diff(cube, 2.0, 0.1) == pytest.approx(12.01, abs=1e-9)
    assert second_derivative(cube, 2.0, 0.1) == pytest.approx(12.0, abs=1e-9)


# ---------- Case 2: boundary cases ----------
def test_boundary_central_exact_for_quadratics():
    f = lambda x: 3 * x ** 2 - 5 * x + 1       # f' = 6x-5, f'' = 6
    assert central_diff(f, 1.5, 0.5) == pytest.approx(4.0, abs=1e-12)
    assert second_derivative(f, 1.5, 0.5) == pytest.approx(6.0, abs=1e-12)


def test_boundary_constant_function_gives_zero():
    f = lambda x: 7.0
    assert forward_diff(f, 3.0, 0.1) == 0.0
    assert second_derivative(f, 3.0, 0.1) == 0.0


def test_boundary_h_below_float_resolution_warns():
    with pytest.warns(RuntimeWarning):
        forward_diff(math.exp, 1.0, 1e-17)      # 1 + 1e-17 == 1


def test_boundary_data_end_points_use_one_sided_formulas():
    x = np.arange(0, 5, 1.0)
    y = x ** 2
    dy, methods = derivative_from_data(x, y)
    assert methods[0] == "forward" and methods[-1] == "backward"
    assert all(m == "central" for m in methods[1:-1])
    assert dy[2] == pytest.approx(4.0)           # central, exact for x^2
    assert dy[0] == pytest.approx(1.0)           # forward: (1-0)/1 (true value 0)
    assert dy[-1] == pytest.approx(7.0)          # backward: (16-9)/1 (true value 8)


# ---------- Case 3: invalid input must be rejected ----------
@pytest.mark.parametrize("bad_h", [0, -0.1, -1e-9, float("nan"), float("inf")])
@pytest.mark.parametrize("fn", [forward_diff, backward_diff, central_diff, second_derivative])
def test_invalid_h_rejected(fn, bad_h):
    with pytest.raises(ValueError):
        fn(cube, 2.0, bad_h)


def test_non_numeric_h_rejected():
    with pytest.raises(TypeError):
        central_diff(cube, 2.0, "0.1")
    with pytest.raises(TypeError):
        central_diff(cube, 2.0, True)


def test_non_callable_f_rejected():
    with pytest.raises(TypeError):
        forward_diff(5, 2.0, 0.1)


def test_data_not_uniform_rejected():
    with pytest.raises(ValueError, match="uniformly"):
        derivative_from_data([0, 1, 2, 4, 5], [0, 1, 4, 16, 25])


def test_data_repeated_or_reversed_x_rejected():
    with pytest.raises(ValueError, match="increasing"):
        derivative_from_data([0, 1, 1, 2], [0, 1, 2, 3])
    with pytest.raises(ValueError, match="increasing"):
        derivative_from_data([3, 2, 1, 0], [0, 1, 2, 3])


def test_data_nan_or_too_short_rejected():
    with pytest.raises(ValueError):
        derivative_from_data([0, 1, 2], [1.0, float("nan"), 3.0])
    with pytest.raises(ValueError):
        derivative_from_data([0, 1], [1.0, 2.0])


# ---------- Case 4: comparison / convergence ----------
def test_forward_is_first_order_central_is_second_order():
    exact = math.e
    f_big = abs(forward_diff(math.exp, 1.0, 0.1) - exact)
    f_small = abs(forward_diff(math.exp, 1.0, 0.05) - exact)
    c_big = abs(central_diff(math.exp, 1.0, 0.1) - exact)
    c_small = abs(central_diff(math.exp, 1.0, 0.05) - exact)
    assert observed_order(f_big, f_small) == pytest.approx(1.0, abs=0.1)
    assert observed_order(c_big, c_small) == pytest.approx(2.0, abs=0.1)


def test_central_beats_forward_at_same_h():
    exact = math.e
    assert abs(central_diff(math.exp, 1.0, 0.1) - exact) < abs(forward_diff(math.exp, 1.0, 0.1) - exact)


def test_h_table_shows_truncation_then_rounding():
    rows = h_effect_table(math.exp, 1.0, math.e, math.e, hs=(1e-1, 1e-5, 1e-12))
    assert [r["forward_dominant"] for r in rows] == ["truncation", "truncation", "rounding"]
    # error is worst at the two extremes and smallest at the middle h (U-shape)
    assert rows[1]["central_err"] < rows[0]["central_err"]
    assert rows[1]["central_err"] < rows[2]["central_err"]
    assert rows[2]["second_err"] > 1e3           # second derivative is wrecked by rounding


def test_second_derivative_from_data_matches_known_curve():
    x = np.linspace(0, 2, 41)
    d2 = second_derivative_from_data(x, np.sin(x))
    assert np.isnan(d2[0]) and np.isnan(d2[-1])
    assert np.allclose(d2[1:-1], -np.sin(x[1:-1]), atol=1e-3)


def test_format_rate_has_units():
    assert format_rate(2.3, "°C", "h") == "2.3 °C/h"
