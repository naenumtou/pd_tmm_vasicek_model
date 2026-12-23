import numpy as np
import pandas as pd

from scipy.stats import norm

from src.config import BANDS, DEFAULT_BAND, DEFAULT_STATE

# Predicted cycle factor
def predict_cycle_factor(
    model: object,
    X: pd.DataFrame,
    std_params: pd.DataFrame
) -> dict:

    """
    Predict the monthly standardised cycle factor.

    Description:
        The MEVs are standardised with the saved development-period mean
        and standard deviation before predicting, because the model is
        fitted on standardised MEVs. Nothing is recomputed on the
        prediction window.

    Args:
        model (object)              : Fitted OLS model with a constant.
        X (pd.DataFrame)            : Transformed MEVs over the prediction window.
        std_params (pd.DataFrame)   : Saved mean and std by variable.

    Returns:
        dict: {
            "cf_prime" : pd.Series — predicted monthly CF',
            "standardised" : pd.DataFrame — standardised MEVs,
            "used_params" : pd.DataFrame — mean and std applied
        }
    """

    variables = [name for name in model.params.index if name != "const"]
    used_params = std_params.loc[variables, ["mean", "std"]]
    standardised = (X[variables] - used_params["mean"]) / used_params["std"]
    design = standardised.assign(const = 1.0)[model.params.index]

    return {
        "cf_prime": model.predict(design).rename("cf_prime"),
        "standardised": standardised,
        "used_params": used_params
    }

# Annual cycle factor path
def build_annual_path(
    cf_prime: pd.Series,
    lifetime_years: int
) -> pd.DataFrame:

    """
    Average the predicted CF' by calendar year and extend it.

    Description:
        Year 1 is the first calendar year of the prediction window. Years
        beyond the window hold the last predicted annual value.

    Args:
        cf_prime (pd.Series)    : Predicted CF' with a date index.
        lifetime_years (int)    : Lifetime horizon in years.

    Returns:
        pd.DataFrame: Index year (1, 2, ...), columns calendar_year, cf_prime and held.
    """

    annual = cf_prime.groupby(cf_prime.index.year).mean().iloc[:lifetime_years]
    calendar_year = np.arange(annual.index[0], annual.index[0] + lifetime_years)
    path = pd.DataFrame(
        {
            "calendar_year": calendar_year,
            "cf_prime": annual.reindex(calendar_year).ffill().to_numpy(),
            "held": ~np.isin(calendar_year, annual.index)
        },
        index = pd.RangeIndex(1, lifetime_years + 1, name = "year")
    )

    return path

# TTC term structure
def build_ttc_term_structure(
    tmm: pd.DataFrame,
    lifetime_years: int
) -> dict:

    """
    Build the TTC lifetime PD from powers of the migration matrix.

    Description:
        Cumulative PD is the default column of the matrix power. The
        conditional PD is the PD in a year given survival to its start.

    Args:
        tmm (pd.DataFrame)      : Final 9x9 matrix.
        lifetime_years (int)    : Lifetime horizon in years.

    Returns:
        dict: {
            "conditional" : pd.DataFrame — band by year,
            "cumulative" : pd.DataFrame — band by year,
            "marginal" : pd.DataFrame — band by year
        }
    """

    matrix = tmm.loc[BANDS, BANDS].to_numpy()
    default = BANDS.index(DEFAULT_BAND)
    cumulative = np.column_stack([
        np.linalg.matrix_power(matrix, t)[:DEFAULT_STATE, default] for t in range(lifetime_years + 1)
    ])
    marginal = np.diff(cumulative, axis = 1)
    conditional = marginal / (1 - cumulative[:, :-1])

    return _to_frames(conditional, cumulative[:, 1:], marginal)

# PIT calibration
def calibrate_pit(
    conditional: pd.DataFrame,
    cf_prime: pd.Series,
    rho: float
) -> dict:

    """
    Calibrate the conditional TTC PD to PIT for any CF' path.

    Description:
        Applies the Vasicek formula to the conditional one-year PD, where
        a higher CF' gives a higher PD, then rebuilds the cumulative and
        marginal PDs from the survival probability.

    Args:
        conditional (pd.DataFrame)  : Conditional TTC PD, band by year.
        cf_prime (pd.Series)        : Annual CF' indexed by the same years.
        rho (float)                 : Asset correlation.

    Returns:
        dict: {
            "conditional" : pd.DataFrame — band by year,
            "cumulative" : pd.DataFrame — band by year,
            "marginal" : pd.DataFrame — band by year
        }
    """

    cycle = cf_prime.reindex(conditional.columns).to_numpy()
    pit = norm.cdf((norm.ppf(conditional.to_numpy()) + np.sqrt(rho) * cycle) / np.sqrt(1 - rho))
    cumulative = 1 - np.cumprod(1 - pit, axis = 1)
    marginal = np.diff(cumulative, axis = 1, prepend = 0)

    return _to_frames(pit, cumulative, marginal)

# Label term structures
def _to_frames(
    conditional: np.ndarray,
    cumulative: np.ndarray,
    marginal: np.ndarray
) -> dict:

    """
    Label the term structure arrays.

    Description:
        Rows are the performing bands and columns are years from 1.

    Args:
        conditional (np.ndarray)    : Conditional PD.
        cumulative (np.ndarray)     : Cumulative PD.
        marginal (np.ndarray)       : Marginal PD.

    Returns:
        dict: conditional, cumulative and marginal as pd.DataFrame.
    """

    index = pd.Index(BANDS[:DEFAULT_STATE], name = "band")
    columns = pd.RangeIndex(1, conditional.shape[1] + 1, name = "year")
    arrays = {"conditional": conditional, "cumulative": cumulative, "marginal": marginal}

    return {name: pd.DataFrame(values, index = index, columns = columns) for name, values in arrays.items()}

# Long format
def stack_term_structures(
    structures: dict
) -> pd.DataFrame:

    """
    Stack term structures into one long table.

    Description:
        One row per basis, band and year.

    Args:
        structures (dict): Term structures keyed by basis, e.g. TTC and PIT.

    Returns:
        pd.DataFrame: Columns basis, band, year, conditional, cumulative and marginal.
    """

    tables = {
        basis: pd.DataFrame({name: frame.stack() for name, frame in structure.items()})
        for basis, structure in structures.items()
    }

    return pd.concat(tables, names = ["basis"]).reset_index()
