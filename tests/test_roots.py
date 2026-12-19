import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from roots import bisection, newton


def f(t):
    return 2 * t ** 2 + 3 * t - 100


def df(t):
    return 4 * t + 3


def test_bisection_finds_root():
    root, n = bisection(f, 0, 10)
    assert root == pytest.approx(6.360732, abs=1e-4)
    assert abs(f(root)) < 1e-3


def test_newton_finds_root():
    root, n = newton(f, df, 5)
    assert root == pytest.approx(6.360732, abs=1e-4)


def test_newton_uses_fewer_iterations():
    _, n_bis = bisection(f, 0, 10)
    _, n_new = newton(f, df, 5)
    assert n_new < n_bis


def test_bisection_rejects_no_sign_change():
    with pytest.raises(ValueError):
        bisection(f, 8, 10)


def test_newton_zero_derivative():
    with pytest.raises(ValueError):
        newton(lambda x: x ** 2 + 1, lambda x: 2 * x, 0)
