import duckdb
import numpy as np
import pandas as pd

from src.config import (
    BAND_COL, BAND_STATE, DATE_COL, DEFAULT_FLAG, DEFAULT_STATE,
    DEL_COL, ID_COL, PERF_WINDOW, PERIOD_COL
)
from src.data_io import BUCKET, load_data

# Helper functions
# Lag-n columns
def _lag_cols(
    base: str,
    n: int
) -> list[str]:

    """
    Name the forward columns.

    Description:
        Builds the names of the forward columns used in the calculation.

    Args:
        base (str)  : Base column name.
        n (int)     : Number of forward months.

    Returns:
        list[str]: Column names <base>1 to <base>n.
    """

    return [f"{base}{i}" for i in range(1, n + 1)]

# Sequential month index check
def is_sequential_period(
    df: pd.DataFrame,
    period_col: str = PERIOD_COL,
    date_col: str = DATE_COL
) -> bool:

    """
    Check that the period key is a sequential month index.

    Description:
        The period key must map one-to-one to the snapshot month and
        increase by exactly 1 between consecutive calendar months.

    Args:
        df (pd.DataFrame)   : Account-month panel.
        period_col (str)    : Period key column.
        date_col (str)      : Snapshot date column.

    Returns:
        bool: True if the period key is a sequential month index.
    """

    periods = df[[period_col, date_col]].drop_duplicates().sort_values(date_col)
    calendar = periods[date_col].dt.year * 12 + periods[date_col].dt.month

    return bool(
        periods[period_col].diff().dropna().eq(1).all() and
        calendar.diff().dropna().eq(1).all()
    )

# Band state
def add_band_state(
    df: pd.DataFrame,
    band_col: str = BAND_COL,
    del_col: str = DEL_COL,
    default_flag: int = DEFAULT_FLAG
) -> pd.DataFrame:

    """
    Create the integer band state.

    Description:
        Maps score bands B1-B8 to states 0-7 and sets state 8 (B9)
        wherever the account is in default. It must run on the full
        panel, so that defaults after observation can be seen.

    Args:
        df (pd.DataFrame)   : Account-month panel.
        band_col (str)      : Score band column.
        del_col (str)       : DPD bucket column.
        default_flag (int)  : DPD bucket that defines default.

    Returns:
        pd.DataFrame: Panel with band_state appended (NaN if unscored and not in default).
    """

    state = df[band_col].map(BAND_STATE).astype(np.float32)

    return df.assign(band_state = state.mask(df[del_col].eq(default_flag), DEFAULT_STATE))

# Forward performance window
def ever_default_band(
    df: pd.DataFrame,
    id_col: str = ID_COL,
    period_col: str = PERIOD_COL,
    state_col: str = "band_state",
    n_lags: int = PERF_WINDOW
) -> pd.DataFrame:

    """
    Create the performance state over the forward window.

    Description:
        Shifts the band state forward 1 to n_lags months per account.
        Windows of accounts that end early are forward-filled with the
        last observed state. The performance state is default if any
        month in the window (or the observation month) is in default,
        otherwise it is the state at month n_lags.

    Args:
        df (pd.DataFrame)   : Full account-month panel with band state.
        id_col (str)        : Account key.
        period_col (str)    : Period key for sorting.
        state_col (str)     : Integer state column.
        n_lags (int)        : Performance window in months.

    Returns:
        pd.DataFrame: Sorted panel with forward columns, band and band12 appended.
    """

    df = df.sort_values(by = [id_col, period_col])
    grouped = df.groupby(id_col)[state_col]
    window = pd.DataFrame(
        {
            col: grouped.shift(-i)
            for i, col in enumerate(_lag_cols(state_col, n_lags), start = 1)
        }
    )

    # The first forward column is never filled: rows without a next month stay NaN
    window = window.ffill(axis = 1)
    is_default = window.eq(DEFAULT_STATE).any(axis = 1) | df[state_col].eq(DEFAULT_STATE)
    band12 = window[f"{state_col}{n_lags}"].mask(is_default, DEFAULT_STATE)

    return df.assign(**window, band = df[state_col], band12 = band12)

# Waterfall exclusion
def apply_exclusions(
    df: pd.DataFrame,
    rules: dict
) -> dict:

    """
    Apply the exclusion rules in order and log the waterfall.

    Description:
        Each rule is a query that keeps the valid rows. The log follows
        the input format of plot_exclusion().

    Args:
        df (pd.DataFrame)   : Panel before exclusions.
        rules (dict)        : Rule name to pandas query of the rows to keep.

    Returns:
        dict: data (pd.DataFrame) and log (list of [rule, before, after]).
    """

    log = [["Original", len(df), 0]]
    for rule, criteria in rules.items():
        n_before = len(df)
        df = df.query(criteria)
        log.append([rule, n_before, len(df)])
    log.append(["Final", len(df), 0])

    return {"data": df, "log": log}

# Spot check
def spot_check(
    panel: pd.DataFrame,
    sample: pd.DataFrame,
    case: str,
    n_accounts: int = 5,
    seed: int = 42
) -> pd.DataFrame:

    """
    Recompute the performance state of a few accounts from the raw panel.

    Description:
        Draws accounts that default within the window ("default") or that
        end within the window without default ("early_close") and derives
        the expected state directly from the raw DPD bucket and score band,
        without using the forward columns.

    Args:
        panel (pd.DataFrame)    : Full account-month panel.
        sample (pd.DataFrame)   : Sample after exclusions with band and band12.
        case (str)              : "default" or "early_close".
        n_accounts (int)        : Number of accounts to check.
        seed (int)              : Random seed.

    Returns:
        pd.DataFrame: One row per account with band12 and the expected state.
    """

    # Candidate rows from the raw panel
    last_period = panel.groupby(ID_COL)[PERIOD_COL].max()
    last_default = panel.loc[panel[DEL_COL].eq(DEFAULT_FLAG)].groupby(ID_COL)[PERIOD_COL].min()
    months_to_end = sample[ID_COL].map(last_period) - sample[PERIOD_COL]
    months_to_default = sample[ID_COL].map(last_default) - sample[PERIOD_COL]
    if case == "default":
        candidates = sample[months_to_default.between(2, PERF_WINDOW - 1)]
    else:
        candidates = sample[months_to_end.lt(PERF_WINDOW) & months_to_default.isna()]

    picked = (
        candidates.sample(frac = 1, random_state = seed)
        .drop_duplicates(ID_COL)
        .head(n_accounts)
    )

    # Expected state from the raw rows of each account
    rows = []
    for _, row in picked.iterrows():
        raw = panel[
            panel[ID_COL].eq(row[ID_COL]) &
            panel[PERIOD_COL].between(row[PERIOD_COL] + 1, row[PERIOD_COL] + PERF_WINDOW)
        ].sort_values(PERIOD_COL)
        defaulted = raw[DEL_COL].eq(DEFAULT_FLAG).any()
        rows.append(
            {
                ID_COL: row[ID_COL],
                PERIOD_COL: row[PERIOD_COL],
                "months_observed": len(raw),
                "last_band": raw[BAND_COL].iloc[-1],
                "max_del": raw[DEL_COL].max(),
                "band12": int(row["band12"]),
                "expected": DEFAULT_STATE if defaulted else BAND_STATE[raw[BAND_COL].iloc[-1]]
            }
        )

    return pd.DataFrame(rows)

# Count migration
def count_migration(
    date: pd.Series,
    band: pd.Series,
    band12: pd.Series
) -> pd.DataFrame:

    """
    Count migrations by month.

    Description:
        Counts accounts by observation month, starting state and
        performance state.

    Args:
        date (pd.Series)    : Observation date.
        band (pd.Series)    : Starting state (0-8).
        band12 (pd.Series)  : Performance state (0-8).

    Returns:
        pd.DataFrame: Monthly counts with columns date, band, band12 and n.
    """

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(date),
            "band": band.astype(int),
            "band12": band12.astype(int)
        }
    )

    return df.groupby(["date", "band", "band12"], as_index = False).agg(n = ("band", "size"))

# Annual summary
def summarise_by_year(
    migration: pd.DataFrame
) -> pd.DataFrame:

    """
    Summarise migration counts by calendar year.

    Description:
        Shows the number of observation months, the accounts starting in
        B1-B8 and in B9, and the counts by performance state for each
        calendar year.

    Args:
        migration (pd.DataFrame): Output of count_migration().

    Returns:
        pd.DataFrame: One row per year with months, n, start_performing, start_default and performance bands.
    """

    year = migration["date"].dt.year.rename("year")
    counts = migration.pivot_table(
        index = year,
        columns = "band12",
        values = "n",
        aggfunc = "sum",
        fill_value = 0
    )
    counts = counts.rename(columns = {state: band for band, state in BAND_STATE.items()})
    counts.insert(0, "months", migration.groupby(year)["date"].nunique())
    counts.insert(1, "n", migration.groupby(year)["n"].sum())
    start_default = migration["n"].where(migration["band"].eq(DEFAULT_STATE), 0).groupby(year).sum()
    counts.insert(2, "start_performing", counts["n"] - start_default)
    counts.insert(3, "start_default", start_default)

    return counts.rename_axis(columns = None)

# Pooled migration table
def pool_migration(
    migration: pd.DataFrame
) -> pd.DataFrame:

    """
    Pool migration counts over all months.

    Description:
        Sums the monthly counts into one 9x9 table. Row B9 holds the
        account-months already in default at observation.

    Args:
        migration (pd.DataFrame): Output of count_migration().

    Returns:
        pd.DataFrame: 9x9 counts (rows = starting band, columns = performance band).
    """

    states = list(BAND_STATE.values())
    counts = migration.pivot_table(
        index = "band",
        columns = "band12",
        values = "n",
        aggfunc = "sum"
    ).reindex(index = states, columns = states).fillna(0).astype(int)

    return counts.set_axis(list(BAND_STATE), axis = 0).set_axis(list(BAND_STATE), axis = 1)

# Existing dataset check
def compare_saved_sample(
    con: duckdb.DuckDBPyConnection,
    df: pd.DataFrame,
    path: str
) -> str:

    """
    Compare the sample with the dataset already saved in R2.

    Description:
        Protects shared data from being overwritten. The keys and states
        are compared row by row when the target folder already exists.

    Args:
        con (duckdb.DuckDBPyConnection) : Connection from get_connection().
        df (pd.DataFrame)               : Sample to save.
        path (str)                      : Dataset folder inside the bucket.

    Returns:
        str: "missing" (safe to write), "identical" (no write needed) or "different" (stop and ask).
    """

    files = con.execute(f"SELECT file FROM glob('r2://{BUCKET}/{path}/**')").df()
    if files.empty:
        return "missing"

    cols = [ID_COL, PERIOD_COL, "band", "band12"]
    saved = load_data(con, path)
    if set(saved.columns) != set(df.columns):
        return "different"
    saved = saved[cols].sort_values(cols[:2]).reset_index(drop = True)
    new = df[cols].sort_values(cols[:2]).reset_index(drop = True)
    is_same = len(saved) == len(new) and bool((saved == new).all(axis = None))

    return "identical" if is_same else "different"
