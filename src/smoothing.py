import numpy as np
import pandas as pd

from scipy.optimize import minimize

from src.config import BANDS, DEFAULT_BAND, DEFAULT_STATE, NOTCH_CAP

DIRECTIONS = ("upgrade", "downgrade")
PARAMS = ("a", "b", "c", "q")
MAX_DECAY = -1e-6 #SLSQP accepts q <= bound only, so q < 0 is set as q <= -1e-6
TOLERANCE = 1e-9 #Numerical tolerance of the monotonicity checks

# Helper functions
# Off-diagonal cells
def _cells(
    direction: str,
    max_notch: int = DEFAULT_STATE - 1
) -> dict:

    """
    List the off-diagonal cells of one direction.

    Description:
        Upgrades are below the diagonal and downgrades are above it.
        Starting band s runs from 1 (B1) to 8 (B8).

    Args:
        direction (str) : "upgrade" or "downgrade".
        max_notch (int) : Largest notch distance included.

    Returns:
        dict: row, col (matrix positions), s (starting band) and n (notch distance).
    """

    row, col = np.indices((DEFAULT_STATE, DEFAULT_STATE)).reshape(2, -1)
    distance = row - col if direction == "upgrade" else col - row
    keep = (distance >= 1) & (distance <= max_notch)

    return {"row": row[keep], "col": col[keep], "s": row[keep] + 1.0, "n": distance[keep].astype(float)}

# Smoothing function
def migration_function(
    s: np.ndarray,
    n: np.ndarray,
    params: np.ndarray
) -> np.ndarray:

    """
    Evaluate the smoothing function.

    Description:
        f(s, n) = (a * s^2 + b * s + c) * exp(q * n).

    Args:
        s (np.ndarray)      : Starting band (1 to 8).
        n (np.ndarray)      : Notch distance.
        params (np.ndarray) : a, b, c and q.

    Returns:
        np.ndarray: Fitted migration probabilities.
    """

    a, b, c, q = params

    return (a * s ** 2 + b * s + c) * np.exp(q * n)

# Absolute-difference fit of one curve
def _fit_absolute(
    curve: callable,
    start: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray
) -> np.ndarray:

    """
    Fit a curve by weighted absolute difference.

    Description:
        The absolute differences enter as extra variables d with
        -d <= target - curve <= d, so that the problem stays smooth for
        SLSQP.

    Args:
        curve (callable)        : Function of the parameters that returns the fitted values.
        start (np.ndarray)      : Initial parameters.
        target (np.ndarray)     : Observed values.
        weights (np.ndarray)    : Weight of each value.

    Returns:
        np.ndarray: Fitted parameters.
    """

    start = np.asarray(start, dtype = float)
    n_params = len(start)
    cost = np.concatenate([np.zeros(n_params), weights / weights.sum()])

    def bounds_gap(
        x: np.ndarray
    ) -> np.ndarray:

        """
        Gap between the extra variables and the absolute differences.

        Description:
            Every value must be >= 0.

        Args:
            x (np.ndarray): Parameters followed by the differences.

        Returns:
            np.ndarray: Constraint values.
        """

        residual = target - curve(x[:n_params])

        return np.concatenate([x[n_params:] - residual, x[n_params:] + residual])

    result = minimize(
        lambda x: float(cost @ x),
        np.concatenate([start, np.abs(target - curve(start))]),
        jac = lambda x: cost,
        method = "SLSQP",
        constraints = {"type": "ineq", "fun": bounds_gap},
        options = {"ftol": 1e-12, "maxiter": 2000}
    )
    if not result.success:
        raise ValueError(f"Initial fit did not converge: {result.message}")

    return result.x[:n_params]

# Initial values
def fit_initial(
    raw: pd.DataFrame,
    weights: np.ndarray,
    direction: str,
    notch_cap: int = NOTCH_CAP
) -> dict:

    """
    Fit the notch and starting-band shapes separately as initial values.

    Description:
        Exponential p * exp(q * n) on the observation-weighted average rate
        by notch, and a quadratic on the total off-diagonal rate by starting
        band. Both are fitted by absolute difference. The initial (a, b, c)
        is the quadratic multiplied by p.

    Args:
        raw (pd.DataFrame)      : Raw TTC matrix (8x8).
        weights (np.ndarray)    : Share of observations by starting band.
        direction (str)         : "upgrade" or "downgrade".
        notch_cap (int)         : Largest notch distance used to fit.

    Returns:
        dict: p, q, quadratic (a, b, c before scaling) and initial (a, b, c, q).
    """

    cells = _cells(direction, notch_cap)
    rate = raw.to_numpy()[cells["row"], cells["col"]]
    data = pd.DataFrame({"s": cells["s"], "n": cells["n"], "rate": rate, "w": weights[cells["row"]]})

    # Notch shape
    by_notch = data.assign(wr = data["w"] * data["rate"]).groupby("n")[["wr", "w"]].sum()
    notch = by_notch.index.to_numpy()
    p, q = _fit_absolute(
        lambda x: x[0] * np.exp(x[1] * notch),
        start = (0.5, -1.0),
        target = (by_notch["wr"] / by_notch["w"]).to_numpy(),
        weights = np.ones(len(notch))
    )

    # Starting-band shape
    by_band = data.groupby("s")["rate"].sum()
    band_weights = weights[by_band.index.to_numpy(dtype = int) - 1]
    band = by_band.index.to_numpy()
    quadratic = _fit_absolute(
        lambda x: x[0] * band ** 2 + x[1] * band + x[2],
        start = (0.0, 0.0, by_band.mean()),
        target = by_band.to_numpy(),
        weights = band_weights
    )

    return {
        "p": float(p),
        "q": float(q),
        "quadratic": quadratic,
        "initial": np.append(quadratic * p, q)
    }

# Constraints
def constraint_values(
    x: np.ndarray
) -> dict:

    """
    Evaluate the smoothing constraints on every off-diagonal cell.

    Description:
        Every value must be >= 0. The decay rule q < 0 is set as a bound
        in the optimiser.

    Args:
        x (np.ndarray): Upgrade parameters followed by downgrade parameters.

    Returns:
        dict: downgrade_column, upgrade_column, non_negative, diagonal and
              diagonal_largest arrays.
    """

    matrix = fill_matrix(x)["off_diagonal"]
    diagonal = 1 - matrix.sum(axis = 1)
    down = [(i, j) for j in range(DEFAULT_STATE) for i in range(j - 1)]
    up = [(i, j) for j in range(DEFAULT_STATE) for i in range(j + 1, DEFAULT_STATE - 1)]
    off = ~np.eye(DEFAULT_STATE, dtype = bool)

    return {
        "downgrade_column": np.array([matrix[i + 1, j] - matrix[i, j] for i, j in down]),
        "upgrade_column": np.array([matrix[i, j] - matrix[i + 1, j] for i, j in up]),
        "non_negative": matrix[off],
        "diagonal": diagonal,
        "diagonal_largest": (diagonal[:, None] - matrix)[off]
    }

# Fill matrix
def fill_matrix(
    x: np.ndarray
) -> dict:

    """
    Fill the performing matrix from the smoothing function.

    Description:
        Every off-diagonal cell (1 to 7 notches) comes from the function.
        The diagonal is 1 minus the sum of the off-diagonal cells.

    Args:
        x (np.ndarray): Upgrade parameters followed by downgrade parameters.

    Returns:
        dict: off_diagonal (np.ndarray) and matrix (pd.DataFrame, 8x8).
    """

    off_diagonal = np.zeros((DEFAULT_STATE, DEFAULT_STATE))
    for direction, params in zip(DIRECTIONS, np.split(np.asarray(x), 2)):
        cells = _cells(direction)
        off_diagonal[cells["row"], cells["col"]] = migration_function(cells["s"], cells["n"], params)
    matrix = off_diagonal + np.diag(1 - off_diagonal.sum(axis = 1))
    bands = BANDS[:DEFAULT_STATE]

    return {
        "off_diagonal": off_diagonal,
        "matrix": pd.DataFrame(matrix, index = bands, columns = bands)
    }

# Smoothing
def fit_tmm(
    raw: pd.DataFrame,
    weights: np.ndarray,
    notch_cap: int = NOTCH_CAP
) -> dict:

    """
    Fit the smoothing function to the raw TTC matrix.

    Description:
        Minimises the weighted absolute difference over the cells within
        the notch cap with SLSQP. Upgrades and downgrades have their own
        parameters and are linked by the diagonal constraints only. The
        monotonicity constraints hold for every off-diagonal cell. The
        diagonal is not fitted, but no cell in a row may exceed it.

    Args:
        raw (pd.DataFrame)      : Raw TTC matrix (8x8).
        weights (np.ndarray)    : Share of observations by starting band.
        notch_cap (int)         : Largest notch distance used to fit.

    Returns:
        dict: success, message, objective, mean_abs_diff (weighted, per fitting
              cell), initial (dict by direction),
              params (dict by direction), matrix (8x8), round_1 (8x8 from the
              initial values, before the joint fit) and min_slack
              (smallest value of each constraint).
    """

    weights = np.asarray(weights, dtype = float)
    initial = {d: fit_initial(raw, weights, d, notch_cap) for d in DIRECTIONS}
    fit_cells = [np.concatenate(pair) for pair in zip(*[
        (cells["row"], cells["col"]) for cells in (_cells(d, notch_cap) for d in DIRECTIONS)
    ])]
    target = raw.to_numpy()[fit_cells[0], fit_cells[1]]
    cell_weights = weights[fit_cells[0]]

    start = np.concatenate([initial[d]["initial"] for d in DIRECTIONS])
    n_params = len(start)

    # Absolute differences enter as extra variables d with -d <= raw - f <= d,
    # so that the objective and the constraints stay smooth for SLSQP
    def residuals(
        x: np.ndarray
    ) -> np.ndarray:

        """
        Raw less fitted cells within the notch cap.

        Description:
            Uses only the smoothing parameters of the variable vector.

        Args:
            x (np.ndarray): Smoothing parameters followed by the differences.

        Returns:
            np.ndarray: One residual per fitting cell.
        """

        return target - fill_matrix(x[:n_params])["off_diagonal"][fit_cells[0], fit_cells[1]]

    def all_constraints(
        x: np.ndarray
    ) -> np.ndarray:

        """
        Smoothing constraints and absolute-difference constraints.

        Description:
            Every value must be >= 0.

        Args:
            x (np.ndarray): Smoothing parameters followed by the differences.

        Returns:
            np.ndarray: Constraint values.
        """

        residual = residuals(x)
        difference = x[n_params:]

        return np.concatenate([*constraint_values(x[:n_params]).values(), difference - residual, difference + residual])

    cost = np.concatenate([np.zeros(n_params), cell_weights])
    result = minimize(
        lambda x: float(cost @ x),
        np.concatenate([start, np.abs(residuals(start))]),
        jac = lambda x: cost,
        method = "SLSQP",
        bounds = [(None, None), (None, None), (None, None), (None, MAX_DECAY)] * 2 + [(0, None)] * len(target),
        constraints = {"type": "ineq", "fun": all_constraints},
        options = {"ftol": 1e-12, "maxiter": 2000}
    )
    fitted_params = result.x[:n_params]
    objective = float(np.sum(cell_weights * np.abs(residuals(result.x))))
    slack = {rule: float(values.min()) for rule, values in constraint_values(fitted_params).items()}

    return {
        "success": bool(result.success),
        "message": str(result.message),
        "objective": objective,
        "mean_abs_diff": float(objective / cell_weights.sum()),
        "initial": initial,
        "params": {
            d: dict(zip(PARAMS, map(float, params)))
            for d, params in zip(DIRECTIONS, np.split(fitted_params, 2))
        },
        "matrix": fill_matrix(fitted_params)["matrix"],
        "round_1": fill_matrix(np.concatenate([initial[d]["initial"] for d in DIRECTIONS]))["matrix"],
        "min_slack": slack
    }

# Repair of failing row sides
def repair_rows(
    matrix: pd.DataFrame,
    params: dict
) -> dict:

    """
    Repair the row sides that do not strictly decrease from the diagonal.

    Description:
        Each row has an upgrade side and a downgrade side, both starting at
        the diagonal. A side that is strictly decreasing is not changed. In
        a failing side, the total of the diagonal and the side is shared
        again in proportion to exp(q * n), with n = 0 at the diagonal and q
        from the fitted smoothing function. The row total stays at 100%.

    Args:
        matrix (pd.DataFrame)   : Smoothed performing matrix (8x8).
        params (dict)           : Fitted parameters by direction, with q.

    Returns:
        dict: matrix (pd.DataFrame, 8x8) and repaired (list of repaired row sides).
    """

    values = matrix.to_numpy().copy()
    repaired = []
    for i, band in enumerate(matrix.index):
        sides = {"upgrade": np.arange(i, -1, -1), "downgrade": np.arange(i, DEFAULT_STATE)}
        for direction, cells in sides.items():
            if (np.diff(values[i, cells]) < -TOLERANCE).all():
                continue
            decay = np.exp(params[direction]["q"] * np.arange(len(cells)))
            values[i, cells] = values[i, cells].sum() * decay / decay.sum()
            repaired.append(f"{band} {direction}")

    return {
        "matrix": pd.DataFrame(values, index = matrix.index, columns = matrix.columns),
        "repaired": repaired
    }

# Monotonicity check
def check_monotonicity(
    matrix: pd.DataFrame
) -> pd.DataFrame:

    """
    Check the monotonicity rules of a migration matrix.

    Description:
        In an 8x8 performing matrix, every row and every column must
        strictly decrease away from the diagonal, starting at the diagonal
        itself. A 9x9 matrix (after the merge) is checked on the default
        column only, because the default column comes from a separate
        process and rescales the performing rows.

    Args:
        matrix (pd.DataFrame): 8x8 performing matrix or 9x9 merged matrix.

    Returns:
        pd.DataFrame: One row per rule with n_checks, n_fail, worst_gap and passed.
    """

    values = matrix.to_numpy()
    if DEFAULT_BAND in matrix.columns:
        gaps = {"Default column: increasing": np.diff(values[:, DEFAULT_STATE])}
    else:
        upper = [(i, j) for i in range(DEFAULT_STATE) for j in range(i, DEFAULT_STATE - 1)]
        gaps = {
            "Row: downgrade side decreasing from the diagonal": [values[i, j] - values[i, j + 1] for i, j in upper],
            "Row: upgrade side decreasing from the diagonal": [values[j + 1, i + 1] - values[j + 1, i] for i, j in upper],
            "Column: downgrade side decreasing from the diagonal": [values[i + 1, j + 1] - values[i, j + 1] for i, j in upper],
            "Column: upgrade side decreasing from the diagonal": [values[j, i] - values[j + 1, i] for i, j in upper]
        }

    rows = []
    for rule, gap in gaps.items():
        gap = np.asarray(gap)
        n_fail = int((gap <= TOLERANCE).sum())
        rows.append({"rule": rule, "n_checks": len(gap), "n_fail": n_fail, "worst_gap": float(gap.min()), "passed": n_fail == 0})

    return pd.DataFrame(rows).set_index("rule")
