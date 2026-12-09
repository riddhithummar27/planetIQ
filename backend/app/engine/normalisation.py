"""Percentile-based normalisation and pollutant-to-guideline normalisation functions."""


def clamp_0_100(value: float) -> float:
    """Clamp numeric scores cleanly to [0.0, 100.0]."""
    return float(max(0.0, min(100.0, value)))


def normalise_higher_better(x: float | None, p5: float, p95: float) -> float | None:
    """
    Convert an indicator where higher values represent healthier conditions to [0, 100]:
        Score = clamp(100 * (X - P5) / (P95 - P5), 0, 100)
    Returns None cleanly if x is unavailable (never invents data).
    """
    if x is None:
        return None
    denom = p95 - p5
    if abs(denom) < 1e-12:
        return 50.0
    return round(clamp_0_100(100.0 * (float(x) - p5) / denom), 2)


def normalise_higher_worse(x: float | None, p5: float, p95: float) -> float | None:
    """
    Convert an indicator where higher values represent worse conditions to [0, 100]:
        Score = clamp(100 * (1 - (X - P5) / (P95 - P5)), 0, 100)
    Returns None cleanly if x is unavailable (never invents data).
    """
    if x is None:
        return None
    denom = p95 - p5
    if abs(denom) < 1e-12:
        return 50.0
    return round(clamp_0_100(100.0 * (1.0 - (float(x) - p5) / denom)), 2)


def compute_pollution_stress_and_score(
    measured: float | None,
    guideline: float,
    r_critical: float,
) -> tuple[float | None, float | None, float | None]:
    """
    Compute:
        R = Measured / Guideline
        P = 100 * min(1, R / R_critical)
        Air Health Score = 100 - P
    Returns (ratio_r, stress_p, air_health_score), or (None, None, None) if measured is missing.
    """
    if measured is None or guideline <= 0 or r_critical <= 0:
        return None, None, None
    ratio_r = max(0.0, float(measured)) / float(guideline)
    stress_p = 100.0 * min(1.0, ratio_r / float(r_critical))
    air_score = clamp_0_100(100.0 - stress_p)
    return round(ratio_r, 3), round(stress_p, 2), round(air_score, 2)
