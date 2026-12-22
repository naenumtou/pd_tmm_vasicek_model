# Build Spec: Theoretical Migration Matrix (TMM) PD Term Structure

This spec defines a three-notebook project that builds a lifetime PD term structure from score-band migration matrices:

1. Annual migration matrices
2. Through-the-cycle (TTC) adjustment using the Vasicek formula in reverse
3. Functional smoothing into a Theoretical Migration Matrix (TMM)
4. Default-column calibration to an anchor point
5. Point-in-time (PIT) calibration with a cycle factor model

Read the whole spec before you start.

---

## 1. How to work

1. Read this spec, the repo and every reference script before you write code. Then send a short plan and list anything that is unclear. **Write no code until LengYi says go.**
2. Use **one method per step**, exactly as specified. Do not add alternative methods, sensitivity runs or comparison models.
3. **Locked assumptions (Section 4) must not change.** If you think one is wrong, or the data contradicts the spec, or a problem comes up that the spec does not cover: stop, report what you found with evidence, and wait.
4. Never change a test threshold, a constraint or an exclusion rule to make a result pass. If a test fails, report it.
5. Write key checks as `assert` statements in the notebooks (listed in each section).
6. Git: run `git status` before every commit. Never commit data files from R2, credentials or `.env` files. Small aggregated outputs under `data/processed/` may be committed.
7. Notebook markdown, comments and docstrings must not name any bank, vendor or source document. Describe the methodology in generic terms.

## 2. Review stops

| # | When | What to show | Wait for |
|---|---|---|---|
| 0 | After reading the repo and data, before coding | Plan, column check on `behaviour_score` (names, dtypes, `score_band` values, `MOB` range, date range, months per calendar year), `Monthkey` format, MEV date coverage, open questions | Go |
| 1 | NB01 finished | Exclusion waterfall, assert results, migration counts by year | Approval |
| 2 | NB02, after annual ODR / CF / CT / R | Table of annual ODR, CF, CF′; CT, R, μ, σ | Approval |
| 3 | NB02, before smoothing | Observation counts by notch distance (1–7) for upgrades and downgrades | Confirm notch cap |
| 4 | NB02 finished | Final 9×9 TMM, smoothing check table, calibration results, test results | Approval |
| 5 | NB03, after FWL candidate models | Candidate model table | LengYi picks `MODEL_NAME` |
| 6 | NB03 finished | CF′ path, lifetime TTC and PIT curves | Approval |

**Notebook review.** HTML previews are not used. For each finished notebook:
1. Restart the kernel and run all cells top to bottom.
2. Save the notebook with every output.
3. Say it is ready, then wait. LengYi opens it in the editor himself.

---

## 3. Data and paths

### 3.1 Input

| Item | Location | Notes |
|---|---|---|
| Behaviour score panel | R2 `ds-data/processed/behaviour_score/` | Read with `src/data_io.py` (`get_connection`, `load_data`). Credentials come from environment variables. Never hardcode them. |
| MEV data | `data/raw/mev_data.csv` | Same format as the reference FWL project |

**Key columns** (confirm at stop 0):

| Column | Meaning |
|---|---|
| `Br_Con` | Account key |
| `Monthkey` | Monthly period key |
| `AS_OF_DATE` | Snapshot date |
| `del` | DPD bucket: 0 = 0, 1 = 1–30, 2 = 31–60, 3 = 61–90, 4 = 90+ (default) |
| `MOB` | Months on book |
| `score_band` | Behaviour score band, `B1` (best) to `B8` (worst) |

### 3.2 Reference material in the repo

The reference scripts are working code. Reuse them and change only what this spec requires.

| File | Use |
|---|---|
| `src/data_io.py` | R2 read and write. Use as is. |
| `src/data_prep.py` | `ever_default`, `count_migration`. Adapt for score bands (Section 5). |
| `src/regression_model.py` | FWL model. Use as is, with `MODEL_METHOD = "CF"`. |
| `src/stats_testing.py` | Statistical tests called by `regression_model.py`. Use as is. |
| `src/plot_function.py` | Existing plots. Extend for the new plots. |

The workflow follows the public repo `naenumtou/pd_emm_cci_model`, notebooks 01–04. Use them only as a guide to structure. Do **not** bring in the credit cycle index (CCI) part of notebook 02, or the CCI-conditioned matrices of notebook 04.

### 3.3 Outputs

| File | Written by | Content |
|---|---|---|
| R2 `ds-data/processed/tmm_matrix_train/` | NB01 | Account-month sample after exclusions, with `band` and `band12` |
| `data/processed/migration_count.parquet` | NB01 | Monthly counts: `date`, `band`, `band12`, `n` |
| `data/processed/monthly_odr.parquet` | NB02 | `date`, `n`, `defaults`, `odr` |
| `data/processed/annual_odr.parquet` | NB02 | `year`, `n`, `defaults`, `odr`, `cf`, `cf_prime` |
| `data/processed/annual_matrices.parquet` | NB02 | Performing 8×8 hybrid matrices and synthetic TTC matrices for each year (long format) |
| `data/processed/raw_ttc_matrix.parquet` | NB02 | 8×8 raw TTC matrix |
| `data/processed/tmm_matrix.parquet` | NB02 | Final 9×9 TMM |
| `data/processed/default_column.parquet` | NB02 | Band-level ODR, score-equivalent, Bayesian-adjusted ODR, calibrated PD |
| `model/tmm_params.pkl` | NB02 | dict: `ct`, `rho`, `mu`, `sigma`, smoothing parameters, `a`, `b`, `target_ar`, `notch_cap` |
| `data/processed/mev_transformed.parquet`, `mev_sign_transformed.parquet` | NB03 | As in the reference FWL project |
| `model/standardized_params.parquet`, `model/fwl_model.pkl` | NB03 | As in the reference FWL project |
| `data/processed/lifetime_pd.parquet` | NB03 | TTC and PIT term structures (conditional, cumulative, marginal) by band and year |

**Out of scope:** lifetime PD backtest, multiple macroeconomic scenarios and probability weighting, early settlement, Special Mention state.

---

## 4. Locked assumptions

These are LengYi's decisions. Do not change them.

| # | Topic | Decision |
|---|---|---|
| L1 | States | Performing states are `B1`–`B8`. `B9` is the default state. Together they form a 9×9 matrix. There is no Special Mention and no early-settlement state. |
| L2 | Default definition | Default comes from `del == 4` (IFRS 9 definition), not from `score_band`. Score bands only describe migration. |
| L3 | Performance state | `band12` = `B9` if the account is in default at observation or at any month within the next 12 months. Otherwise it is the band at month 12. Windows shorter than 12 months are forward-filled with the last observed band (same as the reference `ever_default`). |
| L4 | Annual matrices | Each calendar year's matrix pools the counts of **every** observation month in that year. A year with fewer than 12 months is still used; this is an assumption. |
| L5 | Performing first | Reverse Vasicek, averaging and smoothing are done on the performing 8×8 block, with rows renormalised to 100% after dropping the `B9` column. The default column is added only at the merge step. |
| L6 | ODR | ODR = defaults (`band12 = B9`) ÷ accounts starting in `B1`–`B8`. Annual ODR pools all months of the year. Monthly ODR uses each month on its own. The monthly and annual ODR use the same population. |
| L7 | Central tendency | CT = **simple average** of the annual ODRs. This matches the equal-weight average used to build the raw TTC matrix. |
| L8 | Asset correlation | R = Basel corporate formula evaluated at CT, with **no** downward adjustment. |
| L9 | Cyclicality | γ = 1, so w = 0 and anchor point AP = CT. |
| L10 | CF′ for reverse Vasicek | CF_t = Φ⁻¹(ODR_t). CF′_t = (CF_t − μ)/σ with theoretical μ = Φ⁻¹(CT)/√(1−R) and σ = √R/√(1−R). |
| L11 | CF′ for the FWL model and PIT | Monthly CF′ standardised with the **sample** mean and std, exactly as `regression_model.py` does for `MODEL_METHOD = "CF"`. The FWL CF′ goes into the PIT formula **directly, with no rescaling**. This is a deliberate model assumption. Do not reconcile this with L10. |
| L12 | Annual CF′ for PIT | Each projection year uses the **average of the predicted CF′ values within that calendar year**: 12 values for a monthly model, 4 for a quarterly model. Years beyond the prediction window hold the last predicted annual CF′. |
| L13 | PIT formula | Plus-sign Vasicek on the **conditional** one-year PD: h^PIT = Φ((Φ⁻¹(h^TTC) + √R·CF′)/√(1−R)). Never apply it to unconditional marginal PDs. |
| L14 | Smoothing | Functional form fitted by weighted **absolute difference** with SLSQP. Monotonicity is enforced through constraints during the fit. The diagonal is never fitted; it equals 1 minus the sum of the off-diagonal cells. One constraint applies to it: in the performing 8×8 matrix, before the merge, no cell in a row may exceed the diagonal (ties allowed). After the fit, only the row sides that do not strictly decrease from the diagonal are repaired (step 13). No other cell is edited. |
| L15 | Notch cap | Default cap is 4 notches, which only limits which cells are used to fit. The final matrix fills every off-diagonal cell up to 7 notches from the fitted function. The cap is confirmed at stop 3. |
| L16 | MEV standardisation | The mean and std of every variable come from the development period only. They are saved once in `standardized_params.parquet` and reused for every prediction, including periods beyond development. Never recompute them. |

---

## 5. Repo layout

```
data/raw/            mev_data.csv
data/processed/      small parquet outputs
model/               pkl outputs
notebooks/           01_data_preparation.ipynb
                     02_theoretical_migration_matrix.ipynb
                     03_pit_model.ipynb
src/                 __init__.py
                     config.py               constants
                     data_io.py              (reference, unchanged)
                     data_prep.py            band state, ever-B9 performance, migration count
                     migration_matrix.py     annual matrices, ODR, CF, CT, R, reverse Vasicek, raw TTC
                     smoothing.py            TMM functional fit, constraints, monotonicity check
                     calibration.py          default column, anchor point test, calibration curve shape test, merge
                     lifetime.py             TTC term structure, conditional PD, PIT calibration
                     regression_model.py     (reference, unchanged)
                     stats_testing.py        (reference, unchanged)
                     plot_function.py        (reference, extended)
README.md
```

Packages: `pandas`, `numpy`, `scipy`, `duckdb`, `pyarrow`, `matplotlib`, `seaborn`, `statsmodels`, `joblib`, plus whatever the reference scripts import.

### `src/config.py` constants

| Constant | Value |
|---|---|
| `ID_COL` | `"Br_Con"` |
| `PERIOD_COL` | `"Monthkey"` |
| `DATE_COL` | `"AS_OF_DATE"` |
| `DEL_COL` | `"del"` |
| `BAND_COL` | `"score_band"` |
| `MOB_COL` | `"MOB"` |
| `DEFAULT_FLAG` | `4` |
| `DEFAULT_BAND` | `"B9"` |
| `BANDS` | `["B1", …, "B9"]`, mapped to integer states 0–8 (8 = default) |
| `MIN_MOB` | `6` (keep rows with `MOB > 6`) |
| `PERF_WINDOW` | `12` |
| `NOTCH_CAP` | `4` |
| `ODR_MONOTONIC_FIX` | exponential fit (see NB02 step 17) |
| `SHAPE_ALPHA` | `0.10` |
| `SHAPE_DISCREPANCY` | `0.05` |
| `SHAPE_EXCESS_ABS` | `(1, 2)` (yellow, red) |
| `SHAPE_EXCESS_REL` | `(0.10, 0.20)` (yellow, red) |
| `ANCHOR_BANDS` | green 0.8–1.2 × PD; yellow 0.7–0.8 or 1.2–1.3 × PD; red otherwise |
| `SHAPE_MONTHS` | `12` (divisor for the effective sample size in the shape test) |
| `PRED_START`, `PRED_END` | `"2020-01-31"`, `"2022-12-31"` (CF′ prediction window; whole calendar years only) |
| `LIFETIME_YEARS` | `10` |

---

## 6. NB01 — `01_data_preparation.ipynb`

**Steps**

1. Load `behaviour_score` from R2. Show its shape, dtypes, date range and `score_band` value counts.
2. Exclusions, recorded in a waterfall (`plot_exclusion`):

| Order | Rule | Reason |
|---|---|---|
| 1 | `MOB <= 6` | Unseasoned accounts |
| 2 | `Monthkey > MAX_PERIOD − 12` | Incomplete 12-month performance window |
| 3 | No next month (first forward value is null) | Nothing to observe |

   Accounts already in default at observation (`del == 4`) are **kept**. They start in `B9` and stay in `B9` (L3). ODR and the calibration sample use only accounts starting in `B1`–`B8` (L6).

3. **Band-completeness check.** After the exclusions, every remaining non-default row has `MOB > 6`, so it must have a `score_band`.
   - `assert` that `score_band` is not null on all remaining non-default rows.
   - If the assert fails, stop and report the count and examples. Do not fill or drop rows.
4. **Band state.** Create `band_state` = `score_band`, and set it to `B9` wherever `del == 4`. This is done on the **full** panel before lagging, so that defaults after observation can be seen. Map B1–B9 to integers 0–8.
5. **Performance state.**
   - Lag `band_state` forward 1–12 months per account.
   - Forward-fill short windows across the lag columns, as in the reference `ever_default`.
   - `band12` = 8 if any lag equals 8; otherwise `band12` = lag 12.
6. **Asserts**
   - `band` is in 0–7 for non-default rows. For rows in default at observation, `band` and `band12` are both 8.
   - `band12` is in 0–8.
   - Spot-check five accounts that default mid-window: `band12` must be 8.
   - Spot-check five accounts that close early: `band12` must equal their last band.
7. `count_migration(date, band, band12)` gives the monthly counts. Export `migration_count.parquet`.
8. Show a table of counts by calendar year and the number of months in each year.
9. Save the training sample to R2 `processed/tmm_matrix_train/`.

**Pitfalls**

- **Run order.** Build the lags (steps 4–5) on the full panel first, then apply the exclusions (step 2) to the observation rows, then run the band-completeness check (step 3).
- **Missing bands inside the window.** Forward-fill is meant only for accounts that end early. Count rows with `MOB > 6`, `del != 4` and a null `score_band` over the full panel, including the last 12 months. If there are any, stop and report.
- **`Monthkey` format.** Rule 2 subtracts 12 from `Monthkey`, so it must be a sequential month index. It is expected to be one already. Confirm at stop 0 with an `assert` that it increases by exactly 1 between consecutive `AS_OF_DATE` months. If it does not, stop and report.

---

## 7. NB02 — `02_theoretical_migration_matrix.ipynb`

Formulas are written in markdown with LaTeX.

**A. ODR, cycle factor and parameters**

1. Monthly ODR per L6. Export `monthly_odr.parquet`.
2. Annual counts per L4. Annual ODR per L6.
3. CT per L7. R from the Basel corporate formula:
   R = 0.12·(1−e^{−50·CT})/(1−e^{−50}) + 0.24·[1 − (1−e^{−50·CT})/(1−e^{−50})]
4. μ, σ, CF_t and CF′_t per L10. Export `annual_odr.parquet`. → **Stop 2**

**B. Annual matrices and raw TTC**

5. For each year, build the performing 8×8 hybrid matrix (L5): drop the `B9` column, then renormalise each row.
6. Reverse Vasicek for each year:
   - Cumulative distribution from the right: RD_hyb(i, j) = Σ_{k ≥ j} P(i, k).
   - RD_TTC = Φ(Φ⁻¹(RD_hyb)·√(1−R) − √R·CF′_t), with γ = 1.
   - Cells with RD = 1 stay 1, and cells with RD = 0 stay 0. Guard against infinities.
   - Difference back to marginals to get the synthetic TTC matrix.
   - `assert` that rows sum to 1 and that no value is negative.
7. Raw TTC matrix = simple average of the synthetic TTC matrices across years, cell by cell. Export the matrices.

**C. Smoothing to TMM (performing 8×8)**

8. → **Stop 3:** show the counts by notch distance.
9. Fitting data:
   - Off-diagonal cells of the raw TTC matrix with notch distance ≤ `NOTCH_CAP`.
   - Starting-grade weights w_s = share of pooled observations (all years) in starting band s.
10. Initial fits (round 1), by **absolute difference**, done separately for upgrades and downgrades:
    - Exponential p·e^{q·n} on the observation-weighted average rate by notch n.
    - Quadratic a·s² + b·s + c on the total off-diagonal rate by starting band s.
11. Combined form, separately for upgrades and downgrades:
    f(s, n) = (a·s² + b·s + c)·e^{q·n}
    - p is absorbed into (a, b, c) for identifiability.
    - Initial (a, b, c) = quadratic fit × p. Initial q = notch fit q.
12. Objective: minimise Σ w_s·|raw − f| over the fitting cells, using SLSQP. The absolute differences enter as extra variables d with −d ≤ raw − f ≤ d, so that the problem stays smooth. Constraints (L14), applied to **every** off-diagonal cell up to 7 notches:

| Rule | Constraint |
|---|---|
| Decay away from the diagonal within a row | q_up < 0, q_down < 0 |
| Column, downgrade side (above the diagonal) | P(i, j) ≤ P(i+1, j) for i + 1 < j |
| Column, upgrade side (below the diagonal) | P(i, j) ≥ P(i+1, j) for i > j |
| Non-negative | f ≥ 0 |
| Diagonal non-negative | Σ off-diagonal per row ≤ 1 |
| Diagonal largest in its row | P(i, i) ≥ P(i, j) for every j ≠ i, where P(i, i) = 1 − Σ off-diagonal |

    If SLSQP reports infeasible or not converged: stop, report which constraints bind, and wait. Do not relax anything.
13. Fill every off-diagonal cell (1–7 notches) from f. Diagonal = 1 − Σ off-diagonal. Then `repair_rows`:
    - Each row has an upgrade side and a downgrade side, both starting at the diagonal. A side that strictly decreases from the diagonal is not changed.
    - In a failing side, keep the total of the diagonal and the side, and share it again in proportion to e^{q·n}, with n = 0 at the diagonal and q from the fitted function of that direction. The row still sums to 100%.
    - Show the matrix before and after the repair. If any rule still fails after the repair: stop and report.
14. `check_monotonicity(matrix)` returns a pass/fail table:
    - Row rule: every row strictly decreases away from the diagonal, starting at the diagonal.
    - Column rule: every column strictly decreases away from the diagonal, starting at the diagonal.
    - The row and column rules are checked on the performing 8×8 matrix **before** the merge, because the default column comes from a separate process.
    - Default column (after the merge): increasing from top to bottom.
    - `assert` that every check passes after the repair.
15. Plots: raw TTC vs TMM heatmaps; fitted vs raw curves by notch and by starting band; absolute-difference heatmap (cells > 10 pp flagged in a table for LengYi to review; no automatic overlay); initial fit (round 1) and joint fit (round 2) vs raw, by notch, by starting band and for each starting band; heatmaps before and after the default column.

**D. Default-column calibration**

Calibration sample: the NB01 training sample, only accounts starting in `B1`–`B8`, pooling all months. The default flag is `band12 == 8`.

16. Inputs:
    - AP = CT (L9).
    - DR_sample = defaults ÷ observations in the sample.
    - n_i and band share_i for each band.
17. Band ODR_i = defaults_i ÷ n_i.
    - If ODR is not strictly increasing from B1 to B8, or any ODR_i is 0, fit ODR_i = α·e^{β·i} and use the fitted values for **all** bands.
    - Fit on log ODR, weighted by n_i, using only bands with ODR_i > 0 (the log of 0 is undefined). If β ≤ 0 or any fitted value is ≥ 1, stop and report.
    - Score-equivalent: s_i = ln(ODR_i/(1−ODR_i)).
18. Bayesian-adjusted ODR (used in the shape test):
    DR_i^adj = DR_i·(AP/DR_s) / [DR_i·(AP/DR_s) + (1−DR_i)·(1−AP)/(1−DR_s)]
19. Target AR = 2·AUC − 1 of band versus default flag on the calibration sample. Ties within a band count as one half (Mann–Whitney).
20. Calibration curve: PD_i = 1/(1 + e^{−(a + b·s_i)}). Solve these two equations with `scipy.optimize.root`:
    - Σ share_i·PD_i = AP
    - Implied AR = target AR, where implied AR uses expected bads n_i·PD_i and goods n_i·(1−PD_i), with the same tie rule.

    Start from b = 1 and a = ln[odds(AP)/odds(DR_s)].
    `assert` that it converged, that |residuals| < 1e-8, and that b > 0.
21. Merge into a 9×9 matrix:
    - Performing block × (1 − PD_i).
    - Column `B9` = PD_i.
    - Row `B9` = (0, …, 0, 1).
    - `assert` that rows sum to 1 (tolerance 1e-10), that every value is ≥ 0, and that the `B9` column increases monotonically.

**E. Tests**

22. **Anchor point test.**
    - DR^AD = w·DR_sample + (1−w)·CT, with w = 0.
    - Implied PD = Σ share_i·PD_i.
    - Traffic light per `ANCHOR_BANDS`.
    - State in markdown that the test passes mechanically when w = 0 and PD is calibrated to AP. Record this as a limitation.
23. **Calibration curve shape test.**
    - For each band, compute a binomial interval around PD_i with N = round(n_i / `SHAPE_MONTHS`) at α = `SHAPE_ALPHA`, widened by ± `SHAPE_DISCREPANCY` (relative).
    - The division corrects for the same account being counted in every month of a year. It affects only the interval width, not PD_i.
    - A deviation is a band where DR_i^adj falls outside its interval.
    - Excess = observed deviations − α × number of bands.
    - Traffic light uses both the absolute and the relative cut-offs; the worse of the two wins.
    - Plot log default rate by band: PD curve, DR^adj points, band counts as bars.
24. Export the outputs and `tmm_params.pkl`. → **Stop 4**

---

## 8. NB03 — `03_pit_model.ipynb`

**A. FWL model**

1. Follow the reference FWL notebook exactly, with `MODEL_METHOD = "CF"`:
   - The dependent variable is the monthly ODR (`monthly_odr.parquet`), indexed by month-end date so that it aligns with the MEV dates. Set `DEP_COL = "odr"`. `prepare_training_set` converts it to CF′.
   - **Expected signs:** remove the reference step that multiplies `sign` by −1. That step is only for CCI. With CF, a higher value means higher PD, so the original signs apply.
   - MEV transformation, univariate and multivariate selection, combinations (max 3), `run_fwl_model` with the reference thresholds, and the OLS/HAC selection masks.
   - Export `standardized_params.parquet` and `fwl_model.pkl`.
2. → **Stop 5:** LengYi picks `MODEL_NAME`. Then plot the backtest of the chosen model.

**B. Predicted CF′**

3. Take the selected MEVs from `mev_transformed.parquet` for `PRED_START` to `PRED_END`. `assert` that there are no missing values and that every calendar year is complete.
4. Standardise the MEVs **before** predicting, because the CF model is fitted on standardised MEVs. Add the constant and predict monthly CF′.
   - Use the development-period mean and std of each MEV from `standardized_params.parquet` (L16). **Never recompute a mean or std on the prediction window**, including any period outside the development sample.
   - `assert` that the mean and std used equal the saved values for every selected MEV.
5. Average the predictions by calendar year (L12). Year 1 is the first year of the window. Hold the last annual value up to `LIFETIME_YEARS`. Show the annual CF′ path.

**C. Lifetime TTC PD** (functions in `lifetime.py`)

6. Cumulative TTC PD: C_t(g) = (M^t)[g, B9] for t = 1..`LIFETIME_YEARS`, where M is the final 9×9 TMM.
7. Conditional TTC PD: h_t = (C_t − C_{t−1})/(1 − C_{t−1}), with C_0 = 0.

**D. PIT calibration**

8. Apply L13 to the conditional PD, with CF′ from step 5 used directly (L11):
   - h_t^PIT = Φ((Φ⁻¹(h_t) + √R·CF′_t)/√(1−R))
   - C_t^PIT = 1 − Π_{k ≤ t}(1 − h_k^PIT)
   - Marginal PIT = C_t^PIT − C_{t−1}^PIT
9. The function takes any CF′ path as input, so other scenarios can be run later without code changes.
10. `assert` that all PDs are in [0, 1], that cumulative PDs (TTC and PIT) are non-decreasing in t, and that they increase from B1 to B8 for every t. Do not assert band ordering on conditional or marginal PDs for t > 1: a valid matrix can break it at long horizons.
11. Plots: annual CF′ path; cumulative PD by band, TTC and PIT side by side; marginal PIT PD by band.
12. Markdown limitations:
    - CF′ enters the PIT formula with sample standardisation, while R, μ and σ are theoretical. As a result, CF′ = 0 gives a PIT PD below the TTC PD (for PDs under 50%), and the size of PIT movements depends on R rather than on the observed ODR volatility.
    - The monthly ODR looks 12 months ahead, so the calendar-year average of CF′ is centred about half a year later than the projection year.
    - The lifetime PIT PD has not been backtested.
13. Export `lifetime_pd.parquet`. → **Stop 6**

---

## 9. Code style

- **Project notebooks.** All functions live in `src/`. Notebook cells only set parameters and call functions.
- **Cell order:** autoreload → imports (`sys.path.insert(0, "..")`, then `from src.<module> import (...)`) → load data → steps → export. Every import goes in the top cell.
- **Strings and spacing:** double quotes only. One space each side of every `=`, including keyword arguments and defaults. No tab alignment.
- **Comments:** header comments are `# Capital first`. Inline comments have one space before `#`, no space after it, and start with a capital (`#Like this`).
- **Docstrings:** every function has a one-line summary plus Description, Args (with types; colons aligned) and Returns.
- **Signatures:** one parameter per line; the closing `) -> type:` on its own line.
- **Return types:** multiple outputs are returned as a dict with snake_case keys, never as a tuple. Cast scalars to `float()`.
- No `print` inside new `src/` functions; print only in notebook cells. Leave the prints in the unchanged reference scripts.
- Code, comments and markdown are in English. Use snake_case for names and UPPER_SNAKE for constants.
- Follow the conventions of the existing reference scripts where they differ in detail.

## 10. Charts

- Matplotlib, `figsize = (7, 4)`, transparent background, no grid, top and right spines hidden, frameless legend.
- Colours: `#7f56d9` (primary), `#2e90fa` (secondary), muted gray for dashed reference lines. Use a purple sequential colormap for heatmaps.
- Every chart gets a short English title. Exceptions: concept diagrams and table-style figures.
- Save notebook figures at full resolution.

## 11. README

Include:
- Project purpose: lifetime PD from migration matrices.
- The three-notebook pipeline as a short diagram.
- Method summary, without naming any source.
- How to run (Codespaces secrets for R2).
- Repo layout.
- Locked assumptions in brief.
- Limitations: no lifetime PD backtest, sample-standardised CF′ in the PIT formula, γ = 1, mechanical anchor point pass, Markov and time-homogeneity assumptions of matrix powers.

## 12. Definition of done

- [ ] All seven review stops (0–6) passed with LengYi's approval.
- [ ] Every `assert` in Sections 6–8 is present and passing.
- [ ] The final 9×9 TMM has rows summing to 1, no negative values, an increasing `B9` column, and a smoothing check table that is all pass.
- [ ] Calibration converged; AP and AR equations hold to 1e-8.
- [ ] Each notebook runs end to end from a fresh kernel and is saved with outputs.
- [ ] Every output in Section 3.3 is written.
- [ ] No source document, bank or vendor is named anywhere.
- [ ] No data or credentials are committed (`git status` checked).
- [ ] README written.
