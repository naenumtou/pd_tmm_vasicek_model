import numpy as np
import pandas as pd

from scipy.optimize import root
from scipy.special import expit, logit
from scipy.stats import binom

from src.config import (
    ANCHOR_BANDS, BANDS, DEFAULT_STATE, SHAPE_ALPHA,
    SHAPE_DISCREPANCY, SHAPE_EXCESS_ABS, SHAPE_EXCESS_REL, SHAPE_MONTHS
)

LIGHTS = ("green", "yellow", "red") #From best to worst

# Band-level default rate
def summarise_band_default(
    migration: pd.DataFrame
) -> pd.DataFrame:

    """
    Summarise defaults by starting band.

    Description:
        Pools all months for accounts starting in B1-B8. The default flag
        is a performance state of B9.

    Args:
        migration (pd.DataFrame): Monthly counts with date, band, band12 and n.

    Returns:
        pd.DataFrame: Index band, columns n, share, defaults and odr.
    """

    performing = migration[migration["band"].lt(DEFAULT_STATE)]
    is_default = performing["band12"].eq(DEFAULT_STATE)
    table = pd.DataFrame(
        {
            "n": performing.groupby("band")["n"].sum(),
            "defaults": performing["n"].where(is_default, 0).groupby(performing["band"]).sum()
        }
    ).reindex(range(DEFAULT_STATE)).fillna(0).astype(int)
    table.insert(1, "share", table["n"] / table["n"].sum())
    table["odr"] = table["defaults"] / table["n"]
    table.index = pd.Index(BANDS[:DEFAULT_STATE], name = "band")

    return table

# Monotonic default rate
def fix_monotonic_odr(
    odr: np.ndarray,
    n: np.ndarray
) -> dict:

    """
    Return a strictly increasing default rate by band.

    Description:
        The observed rates are used when they are strictly increasing and
        above 0. Otherwise alpha * exp(beta * i) is fitted on log ODR,
        weighted by observations, using only bands with a positive ODR,
        and replaces the rates of all bands.

    Args:
        odr (np.ndarray)    : Observed default rate by band.
        n (np.ndarray)      : Observations by band.

    Returns:
        dict: odr (np.ndarray), fitted (bool), alpha and beta (None if not fitted).
    """

    odr = np.asarray(odr, dtype = float)
    if (np.diff(odr) > 0).all() and (odr > 0).all():
        return {"odr": odr, "fitted": False, "alpha": None, "beta": None}

    band = np.arange(1, len(odr) + 1)
    keep = odr > 0
    beta, log_alpha = np.polyfit(band[keep], np.log(odr[keep]), deg = 1, w = np.sqrt(np.asarray(n)[keep]))
    fitted = np.exp(log_alpha + beta * band)
    if beta <= 0 or (fitted >= 1).any():
        raise ValueError("Exponential ODR fit is not valid: stop and report")

    return {"odr": fitted, "fitted": True, "alpha": float(np.exp(log_alpha)), "beta": float(beta)}

# Bayesian adjustment
def adjust_default_rate(
    dr: np.ndarray,
    anchor: float,
    dr_sample: float
) -> np.ndarray:

    """
    Rescale default rates from the sample level to the anchor point.

    Description:
        Bayesian adjustment of the odds with the prior default rate moved
        from the sample default rate to the anchor point.

    Args:
        dr (np.ndarray)     : Default rate by band.
        anchor (float)      : Anchor point.
        dr_sample (float)   : Sample default rate.

    Returns:
        np.ndarray: Adjusted default rate by band.
    """

    bad = np.asarray(dr) * anchor / dr_sample
    good = (1 - np.asarray(dr)) * (1 - anchor) / (1 - dr_sample)

    return bad / (bad + good)

# Accuracy ratio
def compute_ar(
    bads: np.ndarray,
    goods: np.ndarray
) -> float:

    """
    Compute the accuracy ratio of the bands.

    Description:
        AR = 2 * AUC - 1, where AUC is the Mann-Whitney probability that a
        bad is in a worse band than a good. Ties count as one half.

    Args:
        bads (np.ndarray)   : Bads by band, from best to worst.
        goods (np.ndarray)  : Goods by band, from best to worst.

    Returns:
        float: Accuracy ratio.
    """

    bads, goods = np.asarray(bads, dtype = float), np.asarray(goods, dtype = float)
    goods_better = np.cumsum(goods) - goods
    auc = np.sum(bads * (goods_better + 0.5 * goods)) / (bads.sum() * goods.sum())

    return float(2 * auc - 1)

# Calibration curve
def calibrate_pd(
    score: np.ndarray,
    n: np.ndarray,
    anchor: float,
    target_ar: float,
    dr_sample: float
) -> dict:

    """
    Calibrate band PDs to the anchor point and the target accuracy ratio.

    Description:
        PD = 1 / (1 + exp(-(a + b * score))). Solves for a and b so that
        the portfolio PD equals the anchor point and the implied accuracy
        ratio equals the target.

    Args:
        score (np.ndarray)  : Score-equivalent (log-odds of ODR) by band.
        n (np.ndarray)      : Observations by band.
        anchor (float)      : Anchor point.
        target_ar (float)   : Target accuracy ratio.
        dr_sample (float)   : Sample default rate, used for the initial value.

    Returns:
        dict: a, b, pd (np.ndarray), residuals (np.ndarray), success and message.
    """

    score, n = np.asarray(score, dtype = float), np.asarray(n, dtype = float)
    share = n / n.sum()

    # Residuals of the two equations
    def equations(
        x: np.ndarray
    ) -> np.ndarray:

        """
        Residuals of the calibration equations.

        Description:
            Portfolio PD less the anchor point, and implied less target AR.

        Args:
            x (np.ndarray): a and b.

        Returns:
            np.ndarray: Two residuals.
        """

        band_pd = expit(x[0] + x[1] * score)

        return np.array([
            np.sum(share * band_pd) - anchor,
            compute_ar(n * band_pd, n * (1 - band_pd)) - target_ar
        ])

    start = np.array([logit(anchor) - logit(dr_sample), 1.0])
    result = root(equations, start, tol = 1e-12)
    a, b = map(float, result.x)

    return {
        "a": a,
        "b": b,
        "pd": expit(a + b * score),
        "residuals": equations(result.x),
        "success": bool(result.success),
        "message": str(result.message)
    }

# Merge
def merge_default_column(
    performing: pd.DataFrame,
    band_pd: np.ndarray
) -> pd.DataFrame:

    """
    Merge the performing matrix and the default column.

    Description:
        Each performing row is scaled by 1 - PD, the default column holds
        the calibrated PD and the default state is absorbing.

    Args:
        performing (pd.DataFrame)   : Smoothed performing matrix (8x8).
        band_pd (np.ndarray)        : Calibrated PD by band.

    Returns:
        pd.DataFrame: Final 9x9 matrix.
    """

    matrix = np.zeros((DEFAULT_STATE + 1, DEFAULT_STATE + 1))
    matrix[:DEFAULT_STATE, :DEFAULT_STATE] = performing.to_numpy() * (1 - np.asarray(band_pd))[:, None]
    matrix[:DEFAULT_STATE, DEFAULT_STATE] = band_pd
    matrix[DEFAULT_STATE, DEFAULT_STATE] = 1

    return pd.DataFrame(matrix, index = BANDS, columns = BANDS)

# Anchor point test
def anchor_point_test(
    band_pd: np.ndarray,
    share: np.ndarray,
    dr_sample: float,
    ct: float,
    w: float = 0.0
) -> dict:

    """
    Compare the anchor point default rate with the implied portfolio PD.

    Description:
        DR_AD = w * DR_sample + (1 - w) * CT. The traffic light depends on
        DR_AD as a multiple of the implied PD.

    Args:
        band_pd (np.ndarray)    : Calibrated PD by band.
        share (np.ndarray)      : Share of observations by band.
        dr_sample (float)       : Sample default rate.
        ct (float)              : Central tendency.
        w (float)               : Cyclicality weight, 0 when gamma = 1.

    Returns:
        dict: dr_ad, implied_pd, ratio and light.
    """

    dr_ad = w * dr_sample + (1 - w) * ct
    implied_pd = float(np.sum(np.asarray(share) * np.asarray(band_pd)))
    ratio = float(dr_ad / implied_pd)
    light = "red"
    for name in ("yellow", "green"):
        lower, upper = ANCHOR_BANDS[name]
        if lower <= ratio <= upper:
            light = name

    return {"dr_ad": float(dr_ad), "implied_pd": implied_pd, "ratio": ratio, "light": light}

# Calibration curve shape test
def calibration_shape_test(
    band_pd: pd.Series,
    dr_adj: pd.Series,
    n: pd.Series
) -> dict:

    """
    Test the shape of the calibration curve by band.

    Description:
        Builds a two-sided binomial interval around each PD with the
        effective sample size n / 12, then widens it to lower * (1 - d)
        and upper * (1 + d). Excess is the number of bands outside the
        interval less the number expected by chance. The worse of the
        absolute and relative traffic lights is the result.

    Args:
        band_pd (pd.Series) : Calibrated PD by band.
        dr_adj (pd.Series)  : Bayesian-adjusted default rate by band.
        n (pd.Series)       : Observations by band.

    Returns:
        dict: table (pd.DataFrame), deviations, excess, excess_rel,
              light_abs, light_rel and light.
    """

    n_eff = (n / SHAPE_MONTHS).round().astype(int)
    lower = binom.ppf(SHAPE_ALPHA / 2, n_eff, band_pd) / n_eff * (1 - SHAPE_DISCREPANCY)
    upper = binom.ppf(1 - SHAPE_ALPHA / 2, n_eff, band_pd) / n_eff * (1 + SHAPE_DISCREPANCY)
    table = pd.DataFrame(
        {"n": n, "n_eff": n_eff, "pd": band_pd, "lower": lower, "upper": upper, "dr_adj": dr_adj}
    )
    table["deviation"] = (table["dr_adj"] < table["lower"]) | (table["dr_adj"] > table["upper"])

    # Traffic lights
    deviations = int(table["deviation"].sum())
    excess = float(deviations - SHAPE_ALPHA * len(table))
    excess_rel = excess / len(table)
    light_abs = LIGHTS[sum(excess >= cut for cut in SHAPE_EXCESS_ABS)]
    light_rel = LIGHTS[sum(excess_rel >= cut for cut in SHAPE_EXCESS_REL)]

    return {
        "table": table,
        "deviations": deviations,
        "excess": excess,
        "excess_rel": excess_rel,
        "light_abs": light_abs,
        "light_rel": light_rel,
        "light": max(light_abs, light_rel, key = LIGHTS.index)
    }
