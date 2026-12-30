import math
from statistics import NormalDist

def ab_test_conversion(control_conversions: int, control_n: int, treatment_conversions: int, treatment_n: int, alpha: float = 0.05) -> dict:
    """
    Returns lift, z, p_value, ci_low, ci_high and significant for a two-proportion z-test.
    """
    p_c = control_conversions / control_n
    p_t = treatment_conversions / treatment_n
    lift = p_t - p_c

    pooled = (control_conversions + treatment_conversions) / (control_n + treatment_n)
    se_pooled = math.sqrt(pooled * (1.0 - pooled) * (1.0 / control_n + 1.0 / treatment_n))

    if se_pooled == 0.0:
        z = 0.0
        p_value = 1.0
    else:
        z = lift / se_pooled
        dist = NormalDist()
        p_value = 2.0 * dist.cdf(-abs(z))

    se_unpooled = math.sqrt(
        p_c * (1.0 - p_c) / control_n + p_t * (1.0 - p_t) / treatment_n
    )
    z_crit = -NormalDist().inv_cdf(alpha / 2.0)
    margin = z_crit * se_unpooled
    ci_low = lift - margin
    ci_high = lift + margin

    significant = p_value < alpha

    return {
        "lift": float(lift),
        "z": float(z),
        "p_value": float(p_value),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "significant": bool(significant),
    }