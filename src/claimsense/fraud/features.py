"""Feature engineering for the claims table.

Most columns are binned numbers stored as text ("15 to 30" days). Mapping them to ordered ranks keeps
their order, which trees can split on; true categories stay categorical (LightGBM/XGBoost split on them
natively, the linear baseline gets one-hot). Engineered features encode adjuster red flags from the
fraud-indicator guide so the model can use them directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

ORDINAL = {
    "VehiclePrice": ["less than 20000", "20000 to 29000", "30000 to 39000", "40000 to 59000", "60000 to 69000",
                     "more than 69000"],
    "Days_Policy_Accident": ["none", "1 to 7", "8 to 15", "15 to 30", "more than 30"],
    "Days_Policy_Claim": ["none", "8 to 15", "15 to 30", "more than 30"],
    "PastNumberOfClaims": ["none", "1", "2 to 4", "more than 4"],
    "AgeOfVehicle": ["new", "2 years", "3 years", "4 years", "5 years", "6 years", "7 years", "more than 7"],
    "AgeOfPolicyHolder": ["16 to 17", "18 to 20", "21 to 25", "26 to 30", "31 to 35", "36 to 40", "41 to 50",
                          "51 to 65", "over 65"],
    "NumberOfSuppliments": ["none", "1 to 2", "3 to 5", "more than 5"],
    "AddressChange_Claim": ["no change", "4 to 8 years", "2 to 3 years", "1 year", "under 6 months"],
    "NumberOfCars": ["1 vehicle", "2 vehicles", "3 to 4", "5 to 8", "more than 8"],
}
NOMINAL = ["Make", "AccidentArea", "Sex", "MaritalStatus", "Fault", "PolicyType", "VehicleCategory",
           "PoliceReportFiled", "WitnessPresent", "AgentType", "BasePolicy", "DayOfWeek", "DayOfWeekClaimed"]
NUMERIC = ["WeekOfMonth", "WeekOfMonthClaimed", "Age", "Deductible", "DriverRating", "Year"]
ENGINEERED = ["claim_delay_weeks", "accident_weekend", "claim_weekend", "holder_at_fault",
              "no_police_no_witness", "month_num"]
PROTECTED = ["Sex", "MaritalStatus"]


def claim_delay_weeks(month, week, month_claimed, week_claimed) -> np.ndarray:
    """Approximate weeks between accident and claim from month + week-of-month (wraps over new year)."""
    m1 = pd.Series(month).map({m: i for i, m in enumerate(MONTHS)}).to_numpy(dtype=float)
    m2 = pd.Series(month_claimed).map({m: i for i, m in enumerate(MONTHS)}).to_numpy(dtype=float)
    months = (m2 - m1) % 12
    return np.clip(months * 4.33 + (np.asarray(week_claimed, float) - np.asarray(week, float)), 0, None)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for col, levels in ORDINAL.items():
        X[col] = df[col].map({v: i for i, v in enumerate(levels)}).astype(float)  # unseen level -> NaN
    for col in NUMERIC:
        X[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in NOMINAL:
        X[col] = df[col].astype(str)
    X["claim_delay_weeks"] = claim_delay_weeks(df["Month"], df["WeekOfMonth"], df["MonthClaimed"],
                                               df["WeekOfMonthClaimed"])
    X["accident_weekend"] = df["DayOfWeek"].isin(["Saturday", "Sunday"]).astype(float)
    X["claim_weekend"] = df["DayOfWeekClaimed"].isin(["Saturday", "Sunday"]).astype(float)
    X["holder_at_fault"] = (df["Fault"] == "Policy Holder").astype(float)
    X["no_police_no_witness"] = ((df["PoliceReportFiled"] == "No") & (df["WitnessPresent"] == "No")).astype(float)
    X["month_num"] = df["Month"].map({m: i + 1 for i, m in enumerate(MONTHS)}).astype(float)
    return X


def feature_names(engineered: bool = True, protected: bool = True) -> list[str]:
    cols = list(ORDINAL) + NUMERIC + NOMINAL + (ENGINEERED if engineered else [])
    return [c for c in cols if protected or c not in PROTECTED]


def fit_categories(X: pd.DataFrame) -> dict[str, list[str]]:
    return {c: sorted(X[c].dropna().unique().tolist()) for c in NOMINAL if c in X}


def align_categories(X: pd.DataFrame, cats: dict[str, list[str]]) -> pd.DataFrame:
    """Use the training categories everywhere; anything unseen becomes missing rather than an error."""
    X = X.copy()
    for c, levels in cats.items():
        if c in X:
            vals = X[c].astype(object)
            X[c] = pd.Categorical(vals.where(vals.isin(levels)), categories=levels)
    return X


def one_hot(X: pd.DataFrame) -> pd.DataFrame:
    cat_cols = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
    return pd.get_dummies(X, columns=cat_cols, dummy_na=False, dtype=float)


# a typical honest-looking claim, used as the default form in the app and in tests
DEFAULT_CLAIM = {
    "Month": "Mar", "WeekOfMonth": 2, "DayOfWeek": "Tuesday", "Make": "Toyota", "AccidentArea": "Urban",
    "DayOfWeekClaimed": "Wednesday", "MonthClaimed": "Mar", "WeekOfMonthClaimed": 2, "Sex": "Female",
    "MaritalStatus": "Married", "Age": 42, "Fault": "Third Party", "PolicyType": "Sedan - Collision",
    "VehicleCategory": "Sedan", "VehiclePrice": "20000 to 29000", "Deductible": 400, "DriverRating": 2,
    "Days_Policy_Accident": "more than 30", "Days_Policy_Claim": "more than 30", "PastNumberOfClaims": "none",
    "AgeOfVehicle": "5 years", "AgeOfPolicyHolder": "41 to 50", "PoliceReportFiled": "Yes", "WitnessPresent": "Yes",
    "AgentType": "External", "NumberOfSuppliments": "none", "AddressChange_Claim": "no change",
    "NumberOfCars": "1 vehicle", "Year": 1996, "BasePolicy": "Collision",
}
