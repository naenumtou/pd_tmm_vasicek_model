# Column names
ID_COL = "Br_Con" #Primary key
PERIOD_COL = "Monthkey" #Sequential month index
DATE_COL = "AS_OF_DATE" #Snapshot date (month end)
DEL_COL = "del" #DPD bucket
BAND_COL = "score_band" #Behaviour score band
MOB_COL = "MOB" #Months on book

# Default definition and states
DEFAULT_FLAG = 4 #Any values equal to this value will be considered as default
DEFAULT_BAND = "B9" #Default state
BANDS = [f"B{i}" for i in range(1, 10)] #B1 (best) to B8 (worst) and B9 (default)
BAND_STATE = {band: state for state, band in enumerate(BANDS)} #Integer states 0-8
DEFAULT_STATE = BAND_STATE[DEFAULT_BAND] #8

# Sample definition
MIN_MOB = 6 #Keep rows with MOB > 6
PERF_WINDOW = 12 #Performance window in months

# Smoothing
NOTCH_CAP = 4 #Limits only the cells used to fit

# Default column calibration
ODR_MONOTONIC_FIX = "exponential" #Fit used when band ODR is not strictly increasing or has zeros

# Calibration curve shape test
SHAPE_ALPHA = 0.10 #Binomial interval significance level
SHAPE_DISCREPANCY = 0.05 #Interval is widened to lower * (1 - 0.05) and upper * (1 + 0.05)
SHAPE_EXCESS_ABS = (1, 2) #Yellow, red
SHAPE_EXCESS_REL = (0.10, 0.20) #Yellow, red (excess / number of tested bands)
SHAPE_MONTHS = 12 #Divisor for the effective sample size

# Anchor point test (multiples of implied PD)
ANCHOR_BANDS = {
    "green": (0.8, 1.2),
    "yellow": (0.7, 1.3)
} #Red otherwise

# Projection
PRED_START = "2020-01-31" #First month of CF' prediction window
PRED_END = "2022-12-31" #Last month of CF' prediction window
LIFETIME_YEARS = 10 #Lifetime horizon in years
