
import warnings
import pandas as pd
import numpy as np
import statsmodels.api as sm

from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import norm
from statsmodels.stats.diagnostic import normal_ad
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.adfvalues import mackinnonp
from scipy.special import expit

warnings.simplefilter(action = 'ignore', category = pd.errors.PerformanceWarning)
warnings.filterwarnings('ignore', category = RuntimeWarning)
warnings.filterwarnings('ignore', category = UserWarning)

# VIF Test for multicollinearity of independence variables
def vif_test(
    x: np.ndarray
) -> list:

    """
    Variance Inflation Factor (VIF) for multicollinearity.

    Description:
        In modelling development, multicollinearity is a phenomenon in which two or more predictor variables
        in a multiple regression model are highly correlated, meaning that one can be linearly predicted
        from the others with a substantial degree of accuracy.
        
        The Variance Inflation Factor (VIF) computation is used to depict the existence of multicollinearity
        (correlation between independence variables) in a regression analysis. The VIF quantifies how much
        the variance of the estimated regression coefficients are inflated as compared to when the predictor
        variables are not linearly related.

    Args:
        x (np.ndarray): Input data of independence variables MEV(s) in the model.

    Returns:
        List: List of VIF on each independence variables MEV(s) in the model.

    Notes:
        - If the VIF is less than (<) 5, the model is passed multicollinearity assumption.
        - If the VIF is greater than or equal to (>=) 5, the model is not passed multicollinearity assumption.
    """

    # VIF is equal to 1 if only 1 variable in the combination
    if x.shape[1] == 1:
        vif = [0, 1]
    else:
        vif = [variance_inflation_factor(x, i) for i in range(x.shape[1])]
        vif[0] = 0 #Intercept do not need to calculate VIF

    return vif

# Anderson-Darling Test for residual normality
def and_dar_test(
    residual: pd.Series
) -> float:
    
    """
    Anderson-Darling Test for residual normality.

    Description:
        The Anderson-Darling test tests the null hypothesis that a sample is 
        drawn from a population that follows a particular distribution, which is
        a normal distribution in this case. The mean and variance are estimated
        from the sample. The p-value is returned directly from statsmodels normal_ad().

    Args:
        residual (pd.Series): Model residual from statsmodels.

    Returns:
        Float: p-value.

    Notes:
        - If the p-value is greater than (>) 0.05, the residual is followed normal distribution.
        - If the p-value is less than or equal to (<=) 0.05, the model is not passed normality assumption.
    """
    
    _, p_value = normal_ad(np.asarray(residual))

    return p_value

# Engle-Granger Test for residual stationary (Co-integrated)
def coint_test(
    residual: pd.Series,
    n_vars: int
) -> float:

    """
    Engle-Granger Cointegration Test for residual stationary.

    Description:
        The time series model is generally required stationary variables in the model.
        However, it might limit the comprehensive combination if selecting only stationary variables.

        The Engle-Granger Cointegration methodology is leveraged two-stages regression as following.
        First, assuming all independence variables are unit-root (non-stationary).
        Second, using the linear combination of independence variables run regression (With intercept).
        Third, ADF testing on model residuals (No constant and no trend) instead of each independence variables.
        If the residuals are stationary, the independence variables are cointegrated.

        The residuals come from an OLS fit that minimises their variance, so the standard
        Dickey-Fuller critical values overstate stationarity. The p-value is taken from the
        MacKinnon (2010) response surface for cointegration with N = n_vars + 1 variables,
        which is equivalent to statsmodels coint(y, X, trend = "c").

    Args:
        residual (pd.Series) : Model residual from statsmodels (OLS with intercept).
        n_vars (int)         : Number of independent variables in the model (Excluding intercept).

    Returns:
        float: p-value.

    Notes:
        - If the p-value is less than or equal to (<=) 0.1, the residual is stationary.
        - If the p-value is greater than (>) 0.1, the model is not passed stationary assumption.
        - The limitation of Engle-Granger Cointegration methodology:
            - The cointegration result is appropriate for two variables. For multiple variables, the Johansen cointegration test is better.
            - The method assumes a linear cointegrating relationship, which may not hold in all cases.
            - The results can be sensitive to the choice of the dependent variable in the cointegrating regression.
    """

    adf_stat = adfuller(
        residual,
        maxlag = None,
        regression = "n", #No constant and No trend.
        autolag = "AIC"
    )[0]
    p_value = mackinnonp(
        adf_stat,
        regression = "c", #Intercept in the cointegrating regression.
        N = n_vars + 1
    )

    return float(p_value)

# Back-testing
def back_testing(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model: callable,
    model_method: str,
    mean_cf: float = None,
    std_cf: float = None
) -> float:
    
    """
    In-sample back-testing.

    Description:
        The In-sample back-testing or exceed rate evaluates model performance on observations
        that are used to develop the model by comparing values predicted by the model to
        historical values. By calculating prediction intervals at 95% confidence level,
        analysing discrepancies between the actual and prediction. Higher incidence of
        discrepancies does not necessarily mean the model should be rejected.

    Args:
        X_train (pd.DataFrame)          : The transformed MEV(s) Data.
        y_train (pd.Series)             : The dependence variable target data (Logit, CF or CCI).
        model (callable)                : The trained regression model.
        model_method (str)              : Name of the regression method. The function is computed;
                                        1) model_method = "Logit" --> %ODR vs %predicted ODR.
                                        2) model_method = "CF" --> Inverse CF and compute %ODR vs %predicted ODR.
                                        3) model_method = "CCI" --> CCI vs predicted CCI.
        mean_cf (float, optional)       : Mean of CF to inverse calculation for CF Model.
                                        If None, for CCI and Logit models.
        std_cf (float, optional)        : Standard deviation of CF to inverse calculation for CF Model.
                                        If None, for CCI and Logit models.

    Returns:
        Float: Exceed rate.

    Notes:
        - N/A.
    """

    if model_method == "CCI":
        y_pred = model.predict(X_train)
        y_true = y_train.copy()

    if model_method == "Logit":
        y_pred = expit(model.predict(X_train))
        y_true = expit(y_train)

    if model_method == "CF":
        y_pred = pd.Series(norm.cdf((model.predict(X_train)) * std_cf + mean_cf))
        y_true = pd.Series(norm.cdf(y_train * std_cf + mean_cf))

    sd = y_pred.std()
    upper = y_pred + 2 * sd
    lower = y_pred - 2 * sd
    exceed_rate = (y_true.lt(lower).sum() + y_true.gt(upper).sum()) / len(y_true)
    
    return exceed_rate

# Out-sample testing
def out_sample_test(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_method: str,
    mean_cf: float = None,
    std_cf: float = None,
    test_size: int = 12
) -> float:

    """
    Out-sample back-testing.

    Description:
        For the out-of-sample testing or breach rate, a rolling windows approach was leveraged.
        The rolling window segregates the data into training sample and testing sample, with the observations
        are in the rolling window used as the training sample. The model with the selected variables is then
        re-fitting on the training sample and its performance is evaluated on the testing sample by calculating
        prediction intervals at 95% and analysing discrepancies.

        The training window is fixed at half of the data and rolls forward by 1 month.
        Each round tests the next test_size months. For example, 60 months with test_size = 12:
            Round 1  --> train 1-30,  test 31-42
            Round 2  --> train 2-31,  test 32-43
            ...
            Round 19 --> train 19-48, test 49-60

    Args:
        X_train (pd.DataFrame)          : The transformed MEV(s) Data.
        y_train (pd.Series)             : The dependence variable target data (Logit, CF or CCI).
        model_method (str)              : Name of the regression method. The function is computed;
                                        1) model_method = "Logit" --> %ODR vs %predicted ODR.
                                        2) model_method = "CF" --> Inverse CF and compute %ODR vs %predicted ODR.
                                        3) model_method = "CCI" --> CCI vs predicted CCI.
        mean_cf (float, optional)       : Mean of CF to inverse calculation for CF Model.
                                        If None, for CCI and Logit models.
        std_cf (float, optional)        : Standard deviation of CF to inverse calculation for CF Model.
                                        If None, for CCI and Logit models.
        test_size (int)                 : Number of months tested in each round. Default is 12.

    Returns:
        Float: Breach rate.

    Notes:
        - Every round has the same test length, so the late months are not over-weighted.
    """

    size = len(X_train)
    train_size = size // 2 #Fixed training window (half of the data)

    breach = []
    tested = []
    for i in range(train_size, size - test_size + 1): #Roll by 1 month until the last full test window
        X_train_sample, X_test_sample = X_train.iloc[i - train_size:i], X_train.iloc[i:i + test_size]
        y_train_sample, y_test_sample = y_train.iloc[i - train_size:i], y_train.iloc[i:i + test_size]

        #Re-fitting model with the same combination but different periods
        model = sm.OLS(y_train_sample, X_train_sample).fit() #Do not need to constant --> already had in data

        if model_method == "CCI":
            y_pred = model.predict(X_test_sample)
            y_true = y_test_sample.copy()

        if model_method == "Logit":
            y_pred = expit(model.predict(X_test_sample))
            y_true = expit(y_test_sample)

        if model_method == "CF":
            y_pred = pd.Series(norm.cdf((model.predict(X_test_sample)) * std_cf + mean_cf))
            y_true = pd.Series(norm.cdf(y_test_sample * std_cf + mean_cf))

        sd = y_pred.std()
        upper = y_pred + 2 * sd
        lower = y_pred - 2 * sd
        breach.append(y_true.lt(lower).sum() + y_true.gt(upper).sum())
        tested.append(len(y_true))
    breach_total = sum(breach)

    return breach_total / sum(tested) #Divided by number of tested observations
