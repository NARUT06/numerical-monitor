import pytest
from src.error_analysis import error_report


def test_valid_4pct_error_accepted():
    # 1. حالة صحيحة: خطأ 4% مع تفاوت مسموح 5% -> يُقبل
    result = error_report(measured=104.0, true=100.0, tol=0.05)
    assert result["pct_error"] == pytest.approx(4.0)
    assert result["accepted"] is True


def test_boundary_exact_tolerance():
    # 2. حالة حدية: الخطأ يساوي التفاوت بالضبط (5%) -> يُقبل
    result = error_report(measured=105.0, true=100.0, tol=0.05)
    assert result["pct_error"] == pytest.approx(5.0)
    assert result["accepted"] is True


def test_invalid_inputs_rejected():
    # 3. حالة خاطئة تُرفض: القسمة على صفر أو تفاوت غير موجب
    with pytest.raises(ValueError):
        error_report(measured=10.0, true=0.0, tol=0.05)
    with pytest.raises(ValueError):
        error_report(measured=10.0, true=10.0, tol=-0.01)


def test_manual_calculation_match():
    # 4. مقارنة مع الحل اليدوي: true=2.5, measured=2.4
    # abs_error = 0.1, rel_error = 0.1/2.5 = 0.04 (4%)
    result = error_report(measured=2.4, true=2.5, tol=0.05)
    assert result["abs_error"] == pytest.approx(0.1)
    assert result["rel_error"] == pytest.approx(0.04)
    assert result["pct_error"] == pytest.approx(4.0)
    assert result["accepted"] is True
