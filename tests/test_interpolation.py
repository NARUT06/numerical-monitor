import pytest
from src.interpolation import interpolate


def test_linear_interpolation():
    result, method = interpolate([0, 10], [2, 4], 5)
    assert result == pytest.approx(3)
    assert method == "interpolation"


def test_extrapolation():
    result, method = interpolate([0, 10], [2, 4], 15)
    assert result == pytest.approx(5)
    assert method == "extrapolation"


def test_repeated_x_values():
    with pytest.raises(ValueError):
        interpolate([0, 0], [2, 4], 5)


def test_manual_calculation():
    result, method = interpolate([1, 3], [5, 9], 2)
    assert result == pytest.approx(7)
    assert method == "interpolation"

def test_real_project_missing_value():
    result, method = interpolate(
        [11, 13],
        [2.7863, 2.7064],
        12
    )

    assert result == pytest.approx(2.74635)
    assert method == "interpolation"
