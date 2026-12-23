
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import zscore, norm
from scipy.special import expit

# Plot waterfall exclusion
def plot_exclusion(
    log: list
) -> None:
    
    """
    Plot waterfall exclusion.

    Description:
        Plot count of waterfall exclusion on each criteria.

    Args:
        log (list): List of excluded counts.

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - N/A
    """

    df_plot = (
        pd.DataFrame(log, columns = ["Criteria", "Before", "After"])
        .set_index("Criteria")
    )

    colors = ["#808080"] * len(df_plot) #Set color theme --> Gray for excluded rows
    colors[0] = "#2e90fa" #Set color theme --> Secondary
    colors[-1] = "#7f56d9" #Set color theme --> Primary
    height = df_plot["Before"] - df_plot["After"]

    fig, ax = plt.subplots(figsize = (7, 4), facecolor = "none")
    ax.set_facecolor("none")
    bars = ax.bar(df_plot.index, height, bottom = df_plot["After"], color = colors)
    ax.bar_label(bars, labels = [f"{int(x):,}" for x in height], padding = 2, fontsize = 8)
    ax.yaxis.set_major_formatter(lambda x, _: f"{int(x):,}")
    ax.set_title("Waterfall exclusion")
    ax.set_ylabel("Number of observations")
    ax.tick_params(axis = "x", rotation = 20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)
    plt.tight_layout()

    return plt.show()

# Plot matrix
def plot_avg_matrix(
    data: pd.DataFrame
) -> None:
    
    """
    Plot average migration matrix.

    Description:
        Plot average migration matrix for model.

    Args:
        data (pd.DataFrame): Average migration matrix.

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - N/A
    """
    
    fig, axs = plt.subplots(figsize = (10, 6))
    fig.suptitle("Average migration matrix")
    sns.heatmap(
       data, annot = True,
       fmt = '.2%', cmap = 'RdYlGn_r', cbar = False,
       ax = axs
    )
    
    return plt.show()

# Plot series dependence variable
def plot_dep_var(
    y: pd.Series,
    y_target: pd.Series,
    target_label: str
) -> None:
    
    """
    Plot dependence variables for regression model.

    Description:
        Showing the historical dependence variables (logit, CF, CCI) for regression model.

    Args:
        y (pd.Series)           : The actual monthly ODR.
        y_target (pd.Series)    : The transformed dependence variable.
        target_label (str)      : The method name. E.g., "Logit", "CF", "CCI".

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - This function will be called in the src.regression_model in prepare_training_set().
    """
    
    fig, ax = plt.subplots(figsize = (10, 6))
    fig.suptitle("Historical dependence variable")

    ax.plot(y_target, color = PRIMARY, linewidth = 2, label = target_label)
    ax.set_yticklabels([f"{y:.4f}" for y in ax.get_yticks()])

    if target_label != "CCI":
        ax_r = ax.twinx()
        ax_r.plot(y, color = GRAY, linestyle = "--", linewidth = 2, label = "ODR")
        ax_r.set_yticklabels([f"{y * 100:.2f}%" for y in ax_r.get_yticks()])
        lines, labels = ax.get_legend_handles_labels()
        lines_r, labels_r = ax_r.get_legend_handles_labels()
        ax.legend(lines + lines_r, labels + labels_r, loc = "upper right")
    else:
        ax.legend(loc = "upper right")
    plt.tight_layout()
    
    return fig

# Plot univariate result
def plot_univariate(
    df: pd.DataFrame,
    p_threshold: float,
    r2_threshold: float
) -> None:

    """
    Plot univariate result.

    Description:
        Showing the univariate analysis result by plotting R-Square against log10(p-value).
        The red highlights of high R-Square and p-value are shown the wrong intuitive sign.

    Args:
        df (pd.DataFrame)       : The summary table of univariate analysis.
        p_threshold (float)     : p-value threshold.
        r2_threshold (float)    : R-Square threshold.

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - This function will be called in the src.regression_model in single_regression().
    """

    palette = {
        "Pass all 3": "#2ecc71",
        "Wrong sign": "#e74c3c",
        "R² ≤ 50%": "#f39c12",
        "Not significant": "#95a5a6"
    }
    order = ["Not significant", "R² ≤ 50%", "Wrong sign", "Pass all 3"]
    fig, ax = plt.subplots(figsize = (10, 6))
    
    for cat in order:
        sub = df[df["category"] == cat]
        ax.scatter(
            sub["neg_log_p"], sub["r2"],
            c = palette[cat], label = cat,
            alpha = 0.6 if cat != "Pass all 3" else 1.0,
            s = 18 if cat != "Pass all 3" else 30,
            linewidths = 1
        )

    ax.axvline(
        -np.log10(p_threshold), color = "Red", lw = 0.8,
        ls = "--", alpha = 0.6, label = f"p = {p_threshold}"
    )
    ax.axhline(
        r2_threshold, color = "Red", lw = 0.8,
        ls = "--", alpha = 0.6, label = f"R² = {r2_threshold:.0%}"
    )
    ax.set_xlabel("-log10(p-value)")
    ax.set_ylabel("R²")
    ax.set_title("Univariate analysis\n(p-value and R² and Sign)")
    ax.legend(frameon = True, facecolor = 'white', loc = "lower right")
    plt.tight_layout()

    return fig

# Plot multivariate result
def plot_cluster_timeseries(
    X: pd.DataFrame,
    result: pd.DataFrame,
):

    """
    Plot multivariate result.

    Description:
        Showing the multivariate analysis result by plotting Z-Score per cluster.
        The colors highlight of selected time seies MEV(s).

    Args:
        X (pd.DataFrame)        : The transformed MEV(s) Data.
        result (pd.DataFrame)   : The table result from multivariate analysis.

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - This function will be called in the src.regression_model in multivariate_selection().
    """
    
    n_rows = int(np.ceil(result["Cluster"].nunique() / 3)) #Dynamic rows for any number of clusters
    fig, axs = plt.subplots(
        n_rows, 3, figsize = (20, 8 / 3 * n_rows),
        sharex = True, sharey = True,
        squeeze = False
    )
    axs = axs.ravel()
    fig.suptitle("Multivariate analysis\n(Variables clustering)")
    colorG = '#808080' #Set color theme --> Gray

    clusters = sorted(result["Cluster"].unique())

    for ax, cluster in zip(axs, clusters):
        var_list = result.loc[result["Cluster"] == cluster, "Variable"].tolist()
        pass_list = result.loc[(result["Cluster"] == cluster) & (result["pass"] == True), "Variable"].tolist()

        data_z = zscore(X[var_list])
        ax.plot(X.index, data_z, color = colorG, alpha = 0.5, linewidth = 0.5)
        for pass_var in pass_list:
            pass_z = zscore(X[pass_var])      
            ax.plot(X.index, pass_z, linewidth = 2)

        ax.set_yticklabels([f"{y:.4f}" for y in ax.get_yticks()])
        ax.set_title(f"Cluster - {cluster}")

    # Close un-used subplot
    for ax in axs[len(clusters):]:
        ax.set_visible(False)

    fig.supylabel("Z-Score")
    plt.tight_layout(rect = (0.01, 0, 1, 1))

    return fig

# Plot back-testing
def plot_backtest(
    y_train: pd.Series,
    model: dict,
    model_name: str,
    model_method: str,
    std_params: pd.DataFrame = None
) -> None:
    
    """
    Plot model back-testing.

    Description:
        Showing the historical time series between actual and predicted from the model.

    Args:
        y_train (pd.Series)                     : The dependence variable target data (Logit, CF or CCI).
        model (dict)                            : The dictionary of all candidate models.
                                                Keys are the candidate models name.
                                                Values are trained model output from sm.OLS().fit().
                                                {keys: values} --> {str: callable}
        model_name (str)                        : The random model name for showing the back-testing.
        model_method (str)                      : Name of the regression method. The function is plotted;
                                                1) model_method = "Logit" --> %ODR vs %predicted ODR.
                                                2) model_method = "CF" --> Inverse CF and compute %ODR vs %predicted ODR.
                                                If model_method = "CF", the std_params must input as pd.DataFrame
                                                3) model_method = "CCI" --> CCI vs predicted CCI.
        std_params (pd.DataFrame, optional)     : The data table contained standardisation parameters.
                                                If None, the model_method must be "Logit" or "CCI".

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - N/A.
    """
    
    # Select model for the test
    model = model[model_name]

    if model_method == "CCI":
        y_pred = model.predict()
        y_true = y_train.copy()

    if model_method == "Logit":
        y_pred = expit(model.predict())
        y_true = expit(y_train)

    if model_method == "CF":
        mean = std_params.loc["Dependence_Variable", "mean"]
        std = std_params.loc["Dependence_Variable", "std"]
        y_pred = pd.Series(norm.cdf((model.predict()) * std + mean))
        y_true = pd.Series(norm.cdf(y_train * std + mean), index = y_train.index)

    sd = y_pred.std()
    upper = y_pred + 2 * sd
    lower = y_pred - 2 * sd

    # Plot    
    fig, ax = plt.subplots(figsize = (10, 6))
    fig.suptitle(f"Back-testing: {model_name}")

    ax.plot(y_true.index, y_true, color = GRAY, linewidth = 2, label = "Actual")
    ax.plot(y_true.index, y_pred, color = PRIMARY, linewidth = 2, label = "Predicted")
    ax.plot(
        y_true.index, upper, color = PRIMARY, linestyle = "--",
        linewidth = 1, alpha = 0.6, label = "+2S.D."
    )
    ax.plot(
        y_true.index, lower, color = PRIMARY, linestyle = "--",
        linewidth = 1, alpha = 0.6, label = "-2S.D."
    )
    ax.plot([], [], ' ', label = f"Adj. R-Square: {model.rsquared_adj * 100:.2f}%")
    
    if model_method != "CCI":
        ax.set_yticklabels([f"{y * 100:.2f}%" for y in ax.get_yticks()])
    else:
        ax.set_yticklabels([f"{y:.4f}" for y in ax.get_yticks()])
        
    ax.legend(frameon = True, facecolor = 'white', loc = "upper right")
    plt.tight_layout()
    
    return plt.show()

# Plot lifetime
def plot_lifetime(
    data: pd.DataFrame
) -> None:
    
    """
    Plot Lifetime PD Term structure.

    Description:
        Plot Lifetime PD Term structure.

    Args:
        data (pd.DataFrame) : Lifetime PD Term structure.

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - N/A
    """
    
    fig, axs = plt.subplots(figsize = (10, 6))
    fig.suptitle("Lifetime PD Term structure")
    
    for idx, row in data.iterrows():
        axs.plot(
            data.columns, row.values, label = f'Bucket {idx}',
            linewidth = 2
        )
    axs.set_yticklabels([f"{y * 100:.2f}%" for y in axs.get_yticks()])
    axs.set_xticklabels([f"{int(x) + 1}" for x in axs.get_xticks()])
    axs.set_xlabel("Years")
    axs.set_ylabel("PD")
    axs.legend(frameon = True, facecolor = 'white')
    plt.tight_layout()

    return plt.show()

# Colour theme of the migration matrix plots
PRIMARY = "#7f56d9"
SECONDARY = "#2e90fa"
GRAY = "#808080"

# Shared chart style
def _style_axes(
    fig: plt.Figure,
    axs: list
) -> None:

    """
    Apply the shared chart style.

    Description:
        Transparent background, no grid and no top or right spines.

    Args:
        fig (plt.Figure)    : Figure to style.
        axs (list)          : Axes to style.

    Returns:
        None: The figure is changed in place.
    """

    fig.patch.set_alpha(0)
    for ax in axs:
        ax.set_facecolor("none")
        ax.grid(False)
        ax.spines[["top", "right"]].set_visible(False)

# Plot matrix heatmap
def plot_matrix_heatmap(
    matrix: pd.DataFrame,
    title: str,
    vmax: float = None
) -> None:

    """
    Plot a migration matrix as a heatmap.

    Description:
        Colours run from green (0%) to red (Upper limit of the scale), with
        each cell labelled in percent.

    Args:
        matrix (pd.DataFrame)   : Matrix of probabilities or absolute differences.
        title (str)             : Chart title.
        vmax (float)            : Upper limit of the colour scale (Default: None).

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig, ax = plt.subplots(figsize = (7, 4))
    sns.heatmap(
        matrix * 100, annot = True, fmt = ".1f", cmap = "RdYlGn_r", cbar = False,
        vmin = 0, vmax = None if vmax is None else vmax * 100,
        linewidths = 1, annot_kws = {"fontsize": 8}, ax = ax
    )
    _style_axes(fig, [ax])
    ax.set_title(title)
    ax.set_xlabel("Band at month 12")
    ax.set_ylabel("Starting band")
    ax.tick_params(length = 0, rotation = 0)
    plt.tight_layout()

    return plt.show()

# Plot fitted against raw off-diagonal rates
def plot_smoothing_fit(
    raw: pd.DataFrame,
    fitted: pd.DataFrame,
    weights: np.ndarray,
    notch_cap: int,
    by: str
) -> None:

    """
    Plot fitted and raw off-diagonal rates.

    Description:
        By notch: observation-weighted average rate at each notch distance.
        By band: total off-diagonal rate of each starting band. Both use
        only the cells within the notch cap.

    Args:
        raw (pd.DataFrame)      : Raw TTC matrix (8x8).
        fitted (pd.DataFrame)   : Smoothed matrix (8x8).
        weights (np.ndarray)    : Share of observations by starting band.
        notch_cap (int)         : Largest notch distance used to fit.
        by (str)                : "notch" or "band".

    Returns:
        Figure: Showing figure from matplotlib.
    """

    row, col = np.indices(raw.shape).reshape(2, -1)
    cells = pd.DataFrame(
        {
            "band": row, "distance": col - row, "w": np.asarray(weights)[row],
            "raw": raw.to_numpy().ravel(), "fitted": fitted.to_numpy().ravel()
        }
    )
    cells["notch"] = cells["distance"].abs()
    cells = cells[cells["notch"].between(1, notch_cap)]

    fig, ax = plt.subplots(figsize = (7, 4))
    for name, color, side in (("Upgrade", PRIMARY, -1), ("Downgrade", SECONDARY, 1)):
        data = cells[np.sign(cells["distance"]).eq(side)]
        if by == "notch":
            rate = data[["raw", "fitted"]].mul(data["w"], axis = 0).groupby(data["notch"]).sum()
            rate = rate.div(data.groupby("notch")["w"].sum(), axis = 0)
        else:
            rate = data.groupby("band")[["raw", "fitted"]].sum()
        ax.plot(rate.index, rate["fitted"] * 100, color = color, linewidth = 2, label = f"{name} fitted")
        ax.plot(rate.index, rate["raw"] * 100, "o", color = color, markersize = 7, label = f"{name} raw")

    if by == "notch":
        ax.set_xticks(range(1, notch_cap + 1))
        ax.set_xlabel("Notch distance")
        ax.set_title("Average migration rate by notch")
    else:
        ax.set_xticks(range(len(raw)), raw.index)
        ax.set_xlabel("Starting band")
        ax.set_title(f"Total off-diagonal rate by starting band (up to {notch_cap} notches)")
    ax.set_ylabel("Migration rate (%)")
    ax.set_ylim(bottom = 0)
    ax.legend(frameon = False)
    _style_axes(fig, [ax])
    plt.tight_layout()

    return plt.show()

# Draw the two rounds of the functional form
def _draw_rounds(
    ax: plt.Axes,
    x: np.ndarray,
    raw: np.ndarray,
    round_1: np.ndarray,
    round_2: np.ndarray
) -> None:

    """
    Draw raw points and the two rounds of the functional form.

    Description:
        Single-cell segments are drawn as short horizontal marks.

    Args:
        ax (plt.Axes)           : Axes to draw on.
        x (np.ndarray)          : Horizontal positions.
        raw (np.ndarray)        : Raw rates.
        round_1 (np.ndarray)    : Rates of the separate fits combined.
        round_2 (np.ndarray)    : Rates after the joint optimisation.

    Returns:
        None: The axes are changed in place.
    """

    marker = {"marker": "_", "markersize": 12, "markeredgewidth": 2.5} if len(x) == 1 else {}
    ax.plot(x, np.multiply(round_1, 100), color = SECONDARY, linewidth = 2, linestyle = "--", label = "Round 1", **marker)
    ax.plot(x, np.multiply(round_2, 100), color = PRIMARY, linewidth = 2, label = "Round 2", **marker)
    ax.plot(x, np.multiply(raw, 100), "o", color = GRAY, markersize = 5, label = "Raw TTC")

# Plot functional form by notch and starting band
def plot_functional_rounds(
    raw: pd.DataFrame,
    round_1: pd.DataFrame,
    round_2: pd.DataFrame,
    weights: np.ndarray,
    notch_cap: int
) -> None:

    """
    Plot the two rounds of the functional form against the raw matrix.

    Description:
        Upper panels: observation-weighted average rate by notch. Lower
        panels: total off-diagonal rate by starting band. Only the cells
        within the notch cap are used.

    Args:
        raw (pd.DataFrame)      : Raw TTC matrix (8x8).
        round_1 (pd.DataFrame)  : Separate fits combined (8x8).
        round_2 (pd.DataFrame)  : Joint optimisation (8x8).
        weights (np.ndarray)    : Share of observations by starting band.
        notch_cap (int)         : Largest notch distance used to fit.

    Returns:
        Figure: Showing figure from matplotlib.
    """

    size = len(raw)
    notches = np.arange(1, notch_cap + 1)
    fig, axs = plt.subplots(2, 2, figsize = (10, 6.5), sharey = "row")
    for col, (name, side) in enumerate((("Upgrade", -1), ("Downgrade", 1))):
        bands = [i for i in range(size) if 0 <= i + side < size]
        by_notch, by_band = [], []
        for matrix in (raw, round_1, round_2):
            values = matrix.to_numpy()
            by_notch.append([
                np.average(
                    np.diagonal(values, offset = side * n),
                    weights = weights[n:] if side < 0 else weights[:size - n]
                )
                for n in notches
            ])
            by_band.append([
                sum(values[i, i + side * n] for n in notches if 0 <= i + side * n < size)
                for i in bands
            ])
        _draw_rounds(axs[0, col], notches, *by_notch)
        _draw_rounds(axs[1, col], bands, *by_band)
        axs[0, col].set_title(f"{name}: average rate by notch")
        axs[1, col].set_title(f"{name}: total rate by starting band")
        axs[0, col].set_xticks(notches)
        axs[0, col].set_xlabel("Notch distance")
        axs[1, col].set_xticks(bands, [raw.index[i] for i in bands])
        axs[1, col].set_xlabel("Starting band")
    for ax in axs[:, 0]:
        ax.set_ylabel("Migration rate (%)")
    for ax in axs[0]:
        ax.set_ylim(0, 37)
    for ax in axs[1]:
        ax.set_ylim(0, 90)
    axs[0, 1].legend(frameon = False)
    _style_axes(fig, axs.ravel())
    plt.tight_layout()

    return plt.show()

# Plot functional form for each starting band
def plot_functional_by_band(
    raw: pd.DataFrame,
    round_1: pd.DataFrame,
    round_2: pd.DataFrame
) -> None:

    """
    Plot the two rounds of the functional form for each starting band.

    Description:
        One panel per starting band with every off-diagonal cell. The
        dotted line marks the diagonal, which is not fitted.

    Args:
        raw (pd.DataFrame)      : Raw TTC matrix (8x8).
        round_1 (pd.DataFrame)  : Separate fits combined (8x8).
        round_2 (pd.DataFrame)  : Joint optimisation (8x8).

    Returns:
        Figure: Showing figure from matplotlib.
    """

    size = len(raw)
    fig, axs = plt.subplots(2, 4, figsize = (13, 6), sharey = True)
    for i, ax in enumerate(axs.ravel()):
        for x in (np.arange(i), np.arange(i + 1, size)):
            if len(x):
                _draw_rounds(ax, x, *(matrix.to_numpy()[i, x] for matrix in (raw, round_1, round_2)))
        ax.axvline(i, color = "#c0c0c0", linewidth = 1, linestyle = ":")
        ax.set_xticks(range(size), raw.columns)
        ax.set_xlim(-0.4, size - 0.6)
        ax.set_ylim(0, 48)
        ax.set_title(f"From {raw.index[i]}")
    for ax in axs[:, 0]:
        ax.set_ylabel("Migration rate (%)")
    for ax in axs[1]:
        ax.set_xlabel("Band at month 12")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    axs[0, 0].legend(handles[:3], labels[:3], frameon = False)
    _style_axes(fig, axs.ravel())
    plt.tight_layout()

    return plt.show()

# Plot calibration curve
def plot_calibration_curve(
    table: pd.DataFrame
) -> None:

    """
    Plot the calibration curve against the adjusted default rate.

    Description:
        Upper panel: PD curve, test interval and adjusted default rate on
        a log scale. Lower panel: observations by band as bars.

    Args:
        table (pd.DataFrame): Table from calibration_shape_test().

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig, (ax, ax_n) = plt.subplots(
        2, 1, figsize = (7, 4), sharex = True, gridspec_kw = {"height_ratios": [3, 1]}
    )
    ax.fill_between(
        table.index, table["lower"], table["upper"],
        color = PRIMARY, alpha = 0.15, linewidth = 0, label = "Test interval"
    )
    ax.plot(table.index, table["pd"], color = PRIMARY, linewidth = 2, label = "Calibrated PD")
    ax.plot(table.index, table["dr_adj"], "o", color = SECONDARY, markersize = 6, label = "Adjusted default rate")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(lambda y, _: f"{y * 100:g}%")
    ax.set_ylabel("Default rate (log)")
    ax.set_title("Calibration curve by band")
    ax.legend(frameon = False)
    ax_n.bar(table.index, table["n"] / 1000, color = GRAY, width = 0.6)
    ax_n.set_ylabel("n (000s)")
    ax_n.set_xlabel("Starting band")
    _style_axes(fig, [ax, ax_n])
    plt.tight_layout()

    return plt.show()

# Plot annual cycle factor path
def plot_cf_path(
    path: pd.DataFrame
) -> None:

    """
    Plot the annual cycle factor path.

    Description:
        Filled markers are predicted years and hollow markers are years
        that hold the last predicted value.

    Args:
        path (pd.DataFrame): Table from build_annual_path().

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig, ax = plt.subplots(figsize = (7, 4))
    ax.axhline(0, color = GRAY, linestyle = "--", linewidth = 1)
    ax.plot(path["calendar_year"], path["cf_prime"], color = PRIMARY, linewidth = 2)
    for held, face, label in ((False, PRIMARY, "Predicted"), (True, "white", "Held at last value")):
        part = path[path["held"].eq(held)]
        ax.plot(
            part["calendar_year"], part["cf_prime"], "o", color = PRIMARY,
            markerfacecolor = face, markersize = 6, label = label
        )
    ax.set_xticks(path["calendar_year"])
    ax.set_xlabel("Calendar year")
    ax.set_ylabel("CF'")
    ax.set_title("Annual cycle factor path")
    ax.legend(frameon = False)
    _style_axes(fig, [ax])
    plt.tight_layout()

    return plt.show()

# Plot PD by band
def plot_pd_by_band(
    data: dict,
    title: str
) -> None:

    """
    Plot PD term structures by band.

    Description:
        One panel per entry with a shared scale. Darker lines are worse
        bands.

    Args:
        data (dict) : Panel title to PD table (Band by year).
        title (str) : Chart title.

    Returns:
        Figure: Showing figure from matplotlib.
    """

    fig, axs = plt.subplots(1, len(data), figsize = (7, 4), sharey = True, squeeze = False)
    for ax, (name, table) in zip(axs[0], data.items()):
        colors = plt.get_cmap("Purples")(np.linspace(0.35, 1, len(table)))
        for color, (band, row) in zip(colors, table.iterrows()):
            ax.plot(row.index, row, color = color, linewidth = 2, label = band)
        ax.set_xlabel("Year")
        ax.set_xticks(table.columns)
        if len(data) > 1:
            ax.set_title(name)
    axs[0][0].yaxis.set_major_formatter(lambda y, _: f"{y * 100:g}%")
    axs[0][0].set_ylabel("PD")
    _style_axes(fig, axs[0])
    fig.suptitle(title)
    handles, labels = axs[0][0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], frameon = False, loc = "center right")
    plt.tight_layout(rect = (0, 0, 0.9, 1))

    return plt.show()
