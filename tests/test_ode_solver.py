import numpy as np
import pytest
from src.ode_solver import euler_method, rk4_method


def test_euler_exponential_growth():
    # 1. حالة صحيحة: dy/dt = y, y(0) = 1 -> بعد خطوة واحدة h=0.1 الناتج 1.1
    t, y = euler_method(lambda t, y: y, t0=0.0, y0=1.0, h=0.1, steps=1)
    assert np.isclose(t[-1], 0.1)
    assert np.isclose(y[-1], 1.1)


def test_rk4_matches_exact_exponential():
    # 2. دقة RK4 مقارنة بالحل التحليلي e^t
    t, y = rk4_method(lambda t, y: y, t0=0.0, y0=1.0, h=0.1, steps=10)
    exact = np.exp(t[-1])
    assert abs(y[-1] - exact) < 1e-5


def test_rk4_more_accurate_than_euler():
    # 3. التأكد إن RK4 أدق من Euler عند نفس حجم الخطوة
    f = lambda t, y: -0.5 * y
    _, y_euler = euler_method(f, t0=0.0, y0=100.0, h=0.5, steps=10)
    t, y_rk4 = rk4_method(f, t0=0.0, y0=100.0, h=0.5, steps=10)
    exact = 100.0 * np.exp(-0.5 * t[-1])
    assert abs(y_rk4[-1] - exact) < abs(y_euler[-1] - exact)


def test_invalid_inputs_rejected():
    # 4. رفض القيم غير الصحيحة (h <= 0 أو steps < 1)
    f = lambda t, y: y
    with pytest.raises(ValueError):
        euler_method(f, 0.0, 1.0, h=0.0, steps=5)
    with pytest.raises(ValueError):
        rk4_method(f, 0.0, 1.0, h=-0.1, steps=5)
    with pytest.raises(ValueError):
        euler_method(f, 0.0, 1.0, h=0.1, steps=0)
