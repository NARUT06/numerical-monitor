import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from integration import trapz, simpson


def test_trapz_constant_power():
    # 5 kW for 4 hours = 20 kWh
    value, unit = trapz([0, 1, 2, 3, 4], [5, 5, 5, 5, 5])
    assert value == pytest.approx(20)
    assert unit == "kW*h"


def test_trapz_linear_is_exact():
    # integral of y = x from 0 to 4 is 8
    value, _ = trapz([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
    assert value == pytest.approx(8)


def test_trapz_unequal_spacing():
    value, _ = trapz([0, 1, 3], [2, 2, 2])
    assert value == pytest.approx(6)


def test_simpson_quadratic_is_exact():
    # integral of y = x^2 from 0 to 4 is 64/3
    x = [0, 1, 2, 3, 4]
    y = [v ** 2 for v in x]
    value, _ = simpson(x, y)
    assert value == pytest.approx(64 / 3)


def test_simpson_unit():
    _, unit = simpson([0, 1, 2], [1, 1, 1], "s", "W")
    assert unit == "W*s"


def test_simpson_rejects_odd_intervals():
    with pytest.raises(ValueError):
        simpson([0, 1, 2, 3], [1, 2, 3, 4])


def test_length_mismatch():
    with pytest.raises(ValueError):
        trapz([0, 1, 2], [1, 2])
    with pytest.raises(ValueError):
        simpson([0, 1, 2], [1, 2])
