def error_report(measured: float, true: float, tol: float = 0.05) -> dict:
    """
    تحسب الخطأ المطلق والنسبي ونسبة الخطأ المئوية ونتيجة القبول.
    """
    if true == 0:
        raise ValueError("True value cannot be zero when computing relative error.")
    if tol <= 0:
        raise ValueError("Tolerance must be greater than zero.")

    abs_error = abs(measured - true)
    rel_error = abs_error / abs(true)
    pct_error = rel_error * 100.0
    accepted = rel_error <= tol

    return {
        "measured": measured,
        "true": true,
        "abs_error": abs_error,
        "rel_error": rel_error,
        "pct_error": pct_error,
        "tolerance_pct": tol * 100.0,
        "accepted": accepted,
    }
