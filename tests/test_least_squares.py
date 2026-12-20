import numpy as np
import pytest
from src.least_squares import fit_line


def test_valid_exact_line():
    # 1. حالة صحيحة: خط مستقيم مثالي y = 2x + 1 (SSE = 0)
    x = [1, 2, 3, 4]
    y = [3, 5, 7, 9]
    a, b, predicted, residuals, sse = fit_line(x, y)
    assert a == pytest.approx(2.0)
    assert b == pytest.approx(1.0)
    assert np.allclose(predicted, y)
    assert np.allclose(residuals, 0.0)
    assert sse == pytest.approx(0.0)


def test_boundary_two_points():
    # 2. حالة حدية: أقل عدد مسموح من النقاط (نقطتين فقط)
    x = [0, 5]
    y = [10, 20]
    a, b, predicted, residuals, sse = fit_line(x, y)
    assert a == pytest.approx(2.0)
    assert b == pytest.approx(10.0)
    assert sse == pytest.approx(0.0)


def test_invalid_inputs_rejected():
    # 3. حالات خاطئة تُرفض: أطوال مختلفة، نقطة واحدة، أو قيم x ثابتة
    with pytest.raises(ValueError):
        fit_line([1, 2], [3])
    with pytest.raises(ValueError):
        fit_line([1], [2])
    with pytest.raises(ValueError):
        fit_line([5, 5, 5], [1, 2, 3])


def test_manual_calculation_match():
    # 4. مقارنة مع الحل اليدوي: نقاط (1,2), (2,3), (3,5)
    # mean_x=2, mean_y=10/3 -> a = 1.5, b = 1/3, SSE = 1/6
    x = [1, 2, 3]
    y = [2, 3, 5]
    a, b, predicted, residuals, sse = fit_line(x, y)
    assert a == pytest.approx(1.5)
    assert b == pytest.approx(1 / 3)
    assert sse == pytest.approx(1 / 6)
