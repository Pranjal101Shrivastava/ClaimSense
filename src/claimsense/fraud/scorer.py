"""Inference wrapper for the fraud bundle: calibrated probability, decision, anomaly score, SHAP reasons."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from claimsense.config import MODELS
from claimsense.fraud.features import align_categories, build_features

READABLE = {
    "Fault": "who was at fault", "BasePolicy": "base policy type", "PolicyType": "policy type",
    "VehicleCategory": "vehicle category", "AddressChange_Claim": "recent address change",
    "PastNumberOfClaims": "number of past claims", "Days_Policy_Accident": "days from policy start to accident",
    "Days_Policy_Claim": "days from policy start to claim", "AgeOfVehicle": "age of vehicle",
    "VehiclePrice": "vehicle price band", "Deductible": "deductible", "Make": "vehicle make",
    "NumberOfSuppliments": "number of supplements", "AgentType": "agent type", "Year": "claim year",
    "Age": "policy holder age", "AgeOfPolicyHolder": "policy holder age band", "claim_delay_weeks": "reporting delay",
    "holder_at_fault": "policy holder at fault", "no_police_no_witness": "no police report and no witness",
    "PoliceReportFiled": "police report filed", "WitnessPresent": "witness present", "DriverRating": "driver rating",
    "MaritalStatus": "marital status", "Sex": "sex", "AccidentArea": "accident area", "month_num": "accident month",
    "accident_weekend": "accident on a weekend", "claim_weekend": "claim filed on a weekend",
    "NumberOfCars": "number of cars on policy", "DayOfWeek": "accident weekday", "DayOfWeekClaimed": "claim weekday",
    "WeekOfMonth": "accident week of month", "WeekOfMonthClaimed": "claim week of month",
    "anomaly_score": "anomaly score",
}


class FraudScorer:
    def __init__(self, path=MODELS / "fraud_model.joblib"):
        b = joblib.load(path)
        self.model, self.calibrator, self.threshold = b["model"], b["calibrator"], b["threshold"]
        self.categories, self.cols, self.base_cols = b["categories"], b["cols"], b["base_cols"]
        self.anomaly, self.use_anom = b["anomaly"], b["use_anomaly_feature"]

    def _frames(self, df: pd.DataFrame):
        X = align_categories(build_features(df), self.categories)[self.base_cols]
        anom = self.anomaly.score(X)
        Xm = X.assign(anomaly_score=anom)[self.cols] if self.use_anom else X
        return Xm, anom

    def score_frame(self, df: pd.DataFrame) -> np.ndarray:
        Xm, _ = self._frames(df)
        return self.calibrator.predict(self.model.predict_proba(Xm)[:, 1])

    def raw_frame(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._frames(df)[0])[:, 1]

    def explain_frame(self, Xm: pd.DataFrame) -> np.ndarray:
        """Exact TreeSHAP values (log-odds) from LightGBM itself; the last column is the bias term."""
        return self.model.predict(Xm, pred_contrib=True)[:, :-1]

    def explain(self, df: pd.DataFrame) -> np.ndarray:
        return self.explain_frame(self._frames(df)[0])

    def score(self, claim: dict, top_k: int = 4) -> dict:
        df = pd.DataFrame([claim])
        Xm, anom = self._frames(df)
        prob = float(self.calibrator.predict(self.model.predict_proba(Xm)[:, 1])[0])
        sv = self.explain(df)[0]
        order = np.argsort(-np.abs(sv))[:top_k]
        factors = [{"feature": self.cols[i], "readable": READABLE.get(self.cols[i], self.cols[i]),
                    "value": str(Xm.iloc[0, i]), "shap": float(sv[i]),
                    "direction": "raises risk" if sv[i] > 0 else "lowers risk"} for i in order]
        return {"probability": prob, "threshold": self.threshold,
                "flag": "REFER" if prob >= self.threshold else "CLEAR",
                "anomaly_score": float(anom[0]), "top_factors": factors}
