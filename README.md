# IFRS 9 PD Models Framework via Theoretical Migration Matrix and Vasicek Single Factor Approach

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&style=for-the-badge)
![Pandas](https://img.shields.io/badge/pandas-Data%20Analysis-purple?logo=pandas&style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-Numerical-green?logo=numpy&style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-Scientific%20Computing-blue?logo=scipy&style=for-the-badge)
![statsmodels](https://img.shields.io/badge/statsmodels-Statistical%20Modeling-red?style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blueviolet?style=for-the-badge)
![MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

This repository builds a **lifetime Probability of Default (PD) term structure from score-band migration matrices** for IFRS 9 Expected Credit Loss (ECL). Annual matrices are adjusted to Through-the-Cycle (TTC) with the Vasicek formula in reverse, smoothed into a **Theoretical Migration Matrix (TMM)**, calibrated to a long-run anchor point, and converted to Point-in-Time (PIT) with a macroeconomic model of the cycle factor.

<p align="center"><img width="1248" height="832" alt="Overview of the lifetime PD framework via theoretical migration matrix" src="images/overview.png" /></p>

## Overview
The implementation emphasises:
- Removing the credit cycle from each annual matrix before averaging
- A smooth and monotonic matrix from a constrained functional form instead of manual overlays
- A default column calibrated separately to the central tendency and the observed accuracy ratio
- PIT calibration on the conditional PD, for any cycle factor path
- Key checks written as `assert` statements in the notebooks

## Project Structure
```
pd_tmm_vasicek_model/
├── .devcontainer/
│   └── devcontainer.json                       #Codespaces / Dev Container setup
├── data/
│   ├── raw/
│   │   └── mev_data.csv                        #Macroeconomic variables (MEV)
│   └── processed/
│       ├── migration_count.parquet             #Monthly migration counts
│       ├── monthly_odr.parquet
│       ├── annual_odr.parquet
│       ├── annual_matrices.parquet             #Hybrid and synthetic TTC matrices by year
│       ├── raw_ttc_matrix.parquet
│       ├── tmm_matrix.parquet                  #Final 9x9 TMM
│       ├── default_column.parquet              #Calibrated PD by band
│       ├── mev_transformed.parquet
│       ├── mev_sign_transformed.parquet
│       └── lifetime_pd.parquet                 #TTC and PIT term structures
├── images/                                     #Infographics and figures exported from notebooks
├── model/
│   ├── tmm_params.pkl                          #CT, asset correlation, smoothing and calibration parameters
│   ├── standardized_params.parquet             #Development-period mean and std of the MEVs and CF
│   └── fwl_model.pkl                           #Candidate forward-looking models
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_theoretical_migration_matrix.ipynb
│   └── 03_pit_model.ipynb
├── src/
│   ├── config.py                               #Constants
│   ├── data_io.py                              #R2 connection, load_data() and save_data()
│   ├── data_prep.py                            #Band state, performance state and migration count
│   ├── migration_matrix.py                     #ODR, cycle factor, reverse Vasicek and raw TTC matrix
│   ├── smoothing.py                            #Functional fit, repair and monotonicity check
│   ├── calibration.py                          #Default column calibration and tests
│   ├── regression_model.py                     #Forward-looking model development
│   ├── stats_testing.py
│   ├── lifetime.py                             #Term structures and PIT calibration
│   └── plot_function.py
├── CLAUDE.md                                   #Data storage guidelines
├── tmm_build_spec.md                           #Build specification
├── LICENSE
├── requirements.txt
└── README.md
```

## How to Run
1. Open the repository in GitHub Codespaces, or install the packages with `pip install -r requirements.txt`.
2. Set `R2_ACCOUNT_ID`, `R2_KEY_ID` and `R2_SECRET` as Codespaces secrets. They are needed only for notebook 01.
3. Run the notebooks in order: 01, 02, 03.

Row-level data is not stored in this repository. It is kept in the Cloudflare R2 bucket `ds-data`:

<div align="center">

| R2 dataset | Description | Used in |
|---|---|:---:|
| `processed/behaviour_score` | Monthly account panel with delinquency bucket and score band | Read by 01 |
| `processed/tmm_matrix_train` | Account-month sample after exclusions | Written by 01 |

</div>

Notebooks 02 and 03 run from the small aggregated files in `data/` and `model/`.

## Project Details
### 1. PD Model
#### 1.1 Theoretical Migration Matrix (TTC)
<p align="center"><img width="1248" height="832" alt="Steps of the theoretical migration matrix" src="images/ttc_overview.png" /></p>

##### 1.1.1 Input Data
**States:** Score bands `B1` (best) to `B8` (worst) are the performing states and `B9` is default. Default means 90+ days past due at observation or at any month within the next 12 months. Otherwise the outcome is the band at month 12, or the last observed band for accounts that end early.

```
Account-months in the panel  : 792,456
MOB <= 6                     : 178,740 excluded
Last 12 months               : 160,330 excluded
No next month                :   6,051 excluded
Final sample                 : 447,335 (July 2014 to February 2019)
```

##### 1.1.2 Cycle Factor
**Central Tendency (CT):** The simple average of the annual observed default rates (ODR). The asset correlation $R$ follows the Basel corporate formula at CT, and each annual ODR gives a standardised cycle factor. A higher value means a worse year.

```math
CF_t = \Phi^{-1}(ODR_t), \qquad CF'_t = \frac{CF_t - \mu}{\sigma}, \qquad \mu = \frac{\Phi^{-1}(CT)}{\sqrt{1-R}}, \qquad \sigma = \frac{\sqrt{R}}{\sqrt{1-R}}
```

<div align="center">

| CT | $R$ | $\mu$ | $\sigma$ |
|:---:|:---:|:---:|:---:|
| 4.95% | 0.1301 | -1.7683 | 0.3867 |

</div>

##### 1.1.3 Reverse Vasicek
**Cycle Removal:** For each annual performing matrix, the probability of ending in band $j$ or worse is moved back to its TTC level. The raw TTC matrix is the simple average of the adjusted annual matrices.

```math
RD^{TTC}_t = \Phi\left(\Phi^{-1}(RD_t)\sqrt{1-R} - \sqrt{R}\,CF'_t\right)
```

<p align="center"><img width="690" height="390" alt="Raw TTC migration matrix by score band" src="images/raw_ttc_matrix.png" /></p>

##### 1.1.4 Smoothing
**Functional Form:** Upgrades and downgrades are fitted separately by starting band $s$ and notch distance $n$, minimising the weighted absolute difference under monotonicity constraints. The diagonal is 1 minus the sum of the other cells.

```math
f(s, n) = (a s^2 + b s + c)\,e^{q n}
```

Row sides that do not strictly decrease from the diagonal are then shared again with the fitted decay. This applied to the upgrade side of `B2`, `B3` and `B8`.

##### 1.1.5 Default Column Calibration
**Calibration Curve:** The band PD is a logistic function of the band log-odds $s_i$. The two parameters are solved so that the portfolio PD equals CT and the implied accuracy ratio equals the observed one (79.67%).

```math
PD_i = \frac{1}{1 + e^{-(a + b\,s_i)}}
```

<div align="center">

| Band | Observed ODR | Calibrated PD |
|:---:|:---:|:---:|
| B1 | 0.09% | 0.12% |
| B2 | 0.32% | 0.40% |
| B3 | 0.75% | 0.93% |
| B4 | 1.86% | 2.32% |
| B5 | 5.44% | 6.74% |
| B6 | 12.31% | 15.04% |
| B7 | 31.35% | 36.63% |
| B8 | 48.04% | 53.98% |

</div>

<p align="center"><img width="690" height="390" alt="Calibration curve and adjusted default rate by band" src="images/calibration_curve.png" /></p>

**Final Matrix:** Each performing row is scaled by $1 - PD_i$ and the default state is absorbing.

<p align="center"><img width="690" height="390" alt="Final 9x9 theoretical migration matrix" src="images/tmm_matrix.png" /></p>

#### 1.2 Forward-looking Model
<p align="center"><img width="1248" height="832" alt="Steps of the forward-looking cycle factor model" src="images/fwl_overview.png" /></p>

**Cycle Factor Regression:** The monthly ODR is converted to a cycle factor, standardised with its sample mean and standard deviation, and regressed on transformed and lagged MEVs. Candidates must pass significance, multicollinearity, normality, stationarity, backtest and expected sign checks.

```
Transformed MEVs           : 840
Passed univariate          : 272
Passed variable clustering :  52
Combinations tested        : 15,327
Candidate models           : 203
Selected model             : MODEL_1308 (Adjusted R-Square 95.41%)
```

<div align="center">

| Variable | Coefficient | HAC p-value | VIF |
|---|:---:|:---:|:---:|
| `COPD_MA6M_LAG6M` | -0.2574 | 0.0003 | 1.5896 |
| `GDP_MA6M_LAG6M` | -0.2335 | 0.0000 | 2.3458 |
| `HHD_C_LAG9M` | 0.6109 | 0.0000 | 2.9463 |

</div>

<p align="center"><img width="660" height="395" alt="Backtest of the selected forward-looking model" src="images/fwl_backtest.png" /></p>

> Note: The residuals are autocorrelated (Durbin-Watson 0.4538), so the model is selected on HAC p-values. It was chosen over candidates with a higher R-Square because its annual predictions stay within the range seen in development.

**Projection:** The MEVs are standardised with the saved development-period mean and standard deviation, never recomputed. Monthly predictions for 2020 to 2022 are averaged by calendar year, and later years hold the 2022 value.

<p align="center"><img width="690" height="390" alt="Annual cycle factor path" src="images/cf_path.png" /></p>

#### 1.3 Lifetime Model
<p align="center"><img width="1248" height="832" alt="Steps from the TTC matrix to the PIT lifetime PD" src="images/lifetime_overview.png" /></p>

**TTC Term Structure:** Cumulative PD is the default column of the matrix power $M^t$. The conditional PD $h_t$ is the PD in year $t$ given survival to its start.

**PIT Term Structure:** The Vasicek formula is applied to the conditional PD.

```math
h^{PIT}_t = \Phi\left(\frac{\Phi^{-1}(h_t) + \sqrt{R}\,CF'_t}{\sqrt{1-R}}\right), \qquad C^{PIT}_t = 1 - \prod_{k \le t}\left(1 - h^{PIT}_k\right)
```

<p align="center"><img width="698" height="397" alt="Cumulative TTC and PIT lifetime PD by band" src="images/lifetime_pd.png" /></p>

### 2. Locked Assumptions
- Default is 90+ days past due. Score bands describe migration only.
- There is no Special Mention or early-settlement state.
- Every calendar year has equal weight, including years with fewer than 12 months.
- The asset correlation has no downward adjustment.
- Cyclicality $\gamma = 1$, so the anchor point equals CT.
- The FWL cycle factor enters the PIT formula directly, with no rescaling.

### 3. Limitations
- **Backtest:** The lifetime PD has not been backtested.
- **Standardisation:** The PIT cycle factor uses sample standardisation while $R$, $\mu$ and $\sigma$ are theoretical. A cycle factor of 0 therefore gives a PIT PD below the TTC PD for PDs under 50%.
- **Cyclicality:** $\gamma = 1$ is assumed, not estimated.
- **Anchor point test:** It passes mechanically because the PDs are calibrated to the anchor point.
- **Matrix powers:** The term structure assumes that migration is Markov and time-homogeneous.
- **Scenarios:** One cycle factor path is used, based on the MEV values in the data file. There is no scenario weighting.

## License
MIT · Built for learning purposes
