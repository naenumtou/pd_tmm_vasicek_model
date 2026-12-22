import numpy as np
import pandas as pd

from scipy.stats import norm

from src.config import BANDS, DEFAULT_STATE

# Observed default rate
def compute_odr(
    migration: pd.DataFrame,
    freq: str
) -> pd.DataFrame:

    """
    Compute the observed default rate (ODR) by month or by year.

    Description:
        ODR = accounts in default within 12 months / accounts starting in
        a performing band. Accounts already in default at observation are
        not in the population. Annual ODR pools all months of the year.

    Args:
        migration (pd.DataFrame)    : Monthly counts with date, band, band12 and n.
        freq (str)                  : "month" or "year".

    Returns:
        pd.DataFrame: Columns date (or year), n, defaults and odr.
    """

    performing = migration[migration["band"].lt(DEFAULT_STATE)]
    if freq == "month":
        key = performing["date"]
    elif freq == "year":
        key = performing["date"].dt.year.rename("year")
    else:
        raise ValueError("freq must be 'month' or 'year'")

    odr = pd.DataFrame(
        {
            "n": performing["n"],
            "defaults": performing["n"].where(performing["band12"].eq(DEFAULT_STATE), 0)
        }
    ).groupby(key).sum()

    return odr.assign(odr = odr["defaults"] / odr["n"]).reset_index()

# Asset correlation
def basel_correlation(
    pd_value: float
) -> float:

    """
    Compute the asset correlation from the Basel corporate formula.

    Description:
        Weighted average of 12% and 24%, where the weight decays with PD.
        No size or other downward adjustment is applied.

    Args:
        pd_value (float): Probability of default.

    Returns:
        float: Asset correlation R.
    """

    weight = (1 - np.exp(-50 * pd_value)) / (1 - np.exp(-50))

    return float(0.12 * weight + 0.24 * (1 - weight))

# Through-the-cycle parameters
def estimate_ttc_params(
    annual_odr: pd.Series
) -> dict:

    """
    Estimate the central tendency and the cycle factor parameters.

    Description:
        CT is the simple average of the annual ODRs. The mean and standard
        deviation of the cycle factor are theoretical values implied by CT
        and the asset correlation.

    Args:
        annual_odr (pd.Series): Annual ODRs.

    Returns:
        dict: ct, rho, mu and sigma.
    """

    ct = float(annual_odr.mean())
    rho = basel_correlation(ct)

    return {
        "ct": ct,
        "rho": rho,
        "mu": float(norm.ppf(ct) / np.sqrt(1 - rho)),
        "sigma": float(np.sqrt(rho) / np.sqrt(1 - rho))
    }

# Cycle factor
def add_cycle_factor(
    annual: pd.DataFrame,
    mu: float,
    sigma: float
) -> pd.DataFrame:

    """
    Add the cycle factor and the standardised cycle factor.

    Description:
        CF is the inverse normal of the ODR. CF' standardises CF with the
        theoretical mean and standard deviation. A higher CF' means a
        higher default rate.

    Args:
        annual (pd.DataFrame)   : Annual ODR table with column odr.
        mu (float)              : Theoretical mean of CF.
        sigma (float)           : Theoretical standard deviation of CF.

    Returns:
        pd.DataFrame: Annual table with cf and cf_prime appended.
    """

    cf = norm.ppf(annual["odr"])

    return annual.assign(cf = cf, cf_prime = (cf - mu) / sigma)

# Annual performing matrices
def build_annual_matrices(
    migration: pd.DataFrame
) -> dict:

    """
    Build the performing 8x8 hybrid matrix of each calendar year.

    Description:
        Pools the counts of every observation month in the year, drops
        the default column and renormalises each row to 100%.

    Args:
        migration (pd.DataFrame): Monthly counts with date, band, band12 and n.

    Returns:
        dict: Year to 8x8 matrix (pd.DataFrame, rows = starting band).
    """

    bands = BANDS[:DEFAULT_STATE]
    states = range(DEFAULT_STATE)
    performing = migration[migration["band"].lt(DEFAULT_STATE) & migration["band12"].lt(DEFAULT_STATE)]

    matrices = {}
    for year, data in performing.groupby(performing["date"].dt.year):
        counts = data.pivot_table(
            index = "band",
            columns = "band12",
            values = "n",
            aggfunc = "sum"
        ).reindex(index = states, columns = states).fillna(0)
        matrix = counts.div(counts.sum(axis = 1), axis = 0)
        matrices[int(year)] = matrix.set_axis(bands, axis = 0).set_axis(bands, axis = 1)

    return matrices

# Reverse Vasicek
def reverse_vasicek(
    matrix: pd.DataFrame,
    rho: float,
    cf_prime: float
) -> pd.DataFrame:

    """
    Remove the credit cycle from a hybrid matrix.

    Description:
        Cumulates each row from the worst band, removes the cycle factor
        with the reverse Vasicek formula (gamma = 1) and differences back
        to migration probabilities. Cumulative values of 0 and 1 are kept.

    Args:
        matrix (pd.DataFrame)   : Performing hybrid matrix, rows sum to 1.
        rho (float)             : Asset correlation.
        cf_prime (float)        : Standardised cycle factor of the year.

    Returns:
        pd.DataFrame: Synthetic TTC matrix with the same shape.
    """

    # Cumulative distribution from the right, rounding noise snapped to 0 and 1
    rd_hyb = matrix.to_numpy()[:, ::-1].cumsum(axis = 1)[:, ::-1]
    is_one = np.isclose(rd_hyb, 1, rtol = 0, atol = 1e-12)
    is_zero = np.isclose(rd_hyb, 0, rtol = 0, atol = 1e-12)
    is_inner = ~(is_one | is_zero)

    # Remove the cycle only from the inner cells (no infinities)
    rd_ttc = is_one.astype(float)
    rd_ttc[is_inner] = norm.cdf(
        norm.ppf(rd_hyb[is_inner]) * np.sqrt(1 - rho) - np.sqrt(rho) * cf_prime
    )

    # Difference back to marginals
    next_rd = np.column_stack([rd_ttc[:, 1:], np.zeros(len(rd_ttc))])

    return pd.DataFrame(rd_ttc - next_rd, index = matrix.index, columns = matrix.columns)

# Average matrix
def average_matrices(
    matrices: dict
) -> pd.DataFrame:

    """
    Average the synthetic TTC matrices across years.

    Description:
        Simple average cell by cell, with equal weight for each year.

    Args:
        matrices (dict): Year to synthetic TTC matrix.

    Returns:
        pd.DataFrame: Raw TTC matrix.
    """

    return sum(matrices.values()) / len(matrices)

# Long format
def stack_matrices(
    matrices: dict,
    matrix_type: str
) -> pd.DataFrame:

    """
    Convert annual matrices to long format for export.

    Description:
        One row per year, starting band and performance band.

    Args:
        matrices (dict)     : Year to matrix.
        matrix_type (str)   : Label of the matrices, e.g. "hybrid".

    Returns:
        pd.DataFrame: Columns year, matrix_type, band, band12 and probability.
    """

    long = pd.concat(matrices, names = ["year", "band"]).rename_axis(columns = "band12")
    long = long.stack().rename("probability").reset_index()
    long.insert(1, "matrix_type", matrix_type)

    return long

# Counts by notch distance
def count_by_notch(
    migration: pd.DataFrame
) -> pd.DataFrame:

    """
    Count performing migrations by notch distance.

    Description:
        Pools all years and splits upgrades and downgrades. Migrations
        to default are not included.

    Args:
        migration (pd.DataFrame): Monthly counts with date, band, band12 and n.

    Returns:
        pd.DataFrame: One row per notch with the number of cells, the count,
                      the share of the direction and the smallest cell count.
    """

    performing = migration[migration["band"].lt(DEFAULT_STATE) & migration["band12"].lt(DEFAULT_STATE)]
    states = range(DEFAULT_STATE)
    counts = performing.pivot_table(
        index = "band",
        columns = "band12",
        values = "n",
        aggfunc = "sum"
    ).reindex(index = states, columns = states).fillna(0).to_numpy()

    rows = []
    for notch in range(1, DEFAULT_STATE):
        row = {"notch": notch, "cells": DEFAULT_STATE - notch}
        for name, offset in (("upgrade", -notch), ("downgrade", notch)):
            cells = np.diagonal(counts, offset = offset)
            row[f"{name}_n"] = int(cells.sum())
            row[f"{name}_min_cell"] = int(cells.min())
        rows.append(row)

    table = pd.DataFrame(rows).set_index("notch")
    for name in ("upgrade", "downgrade"):
        table[f"{name}_share"] = table[f"{name}_n"] / table[f"{name}_n"].sum()
        table[f"{name}_cum_share"] = table[f"{name}_share"].cumsum()

    return table[
        ["cells"] +
        [f"{name}_{col}" for name in ("upgrade", "downgrade") for col in ("n", "share", "cum_share", "min_cell")]
    ]
