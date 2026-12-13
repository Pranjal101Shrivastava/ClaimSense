"""Data and feature tests: leakage-free grouping, cleaning, feature encoding, PSI behaviour."""
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from claimsense.config import params
from claimsense.data.prepare import clean_claims, group_near_duplicates
from claimsense.fraud.features import (
    DEFAULT_CLAIM,
    align_categories,
    build_features,
    claim_delay_weeks,
    feature_names,
    fit_categories,
)
from claimsense.monitoring.drift import psi


def test_near_duplicates_share_a_group():
    y, x = np.mgrid[0:96, 0:96]
    a = Image.fromarray((127 + 120 * np.sin(x / 9.0) * np.cos(y / 13.0)).astype("uint8"))
    a_copy = a.resize((120, 120))                # same picture, different size -> (near) same dHash
    b = Image.fromarray((127 + 120 * np.cos(x / 4.0 + y / 6.0)).astype("uint8"))
    groups = group_near_duplicates([imagehash.dhash(x) for x in (a, a_copy, b)], max_dist=4)
    assert groups[0] == groups[1] != groups[2]


def test_clean_claims_drops_ids_bad_dates_and_zero_age():
    raw = pd.DataFrame([{**DEFAULT_CLAIM, "PolicyNumber": 1, "RepNumber": 2, "FraudFound_P": 0, "Age": 0},
                        {**DEFAULT_CLAIM, "PolicyNumber": 2, "RepNumber": 3, "FraudFound_P": 0, "MonthClaimed": "0"}])
    out = clean_claims(raw, params())
    assert "PolicyNumber" not in out and len(out) == 1 and out["Age"].isna().all()


def test_features_are_ordered_and_engineered():
    late = {**DEFAULT_CLAIM, "Month": "Nov", "MonthClaimed": "Jan", "Fault": "Policy Holder",
            "PoliceReportFiled": "No", "WitnessPresent": "No", "VehiclePrice": "more than 69000"}
    X = build_features(pd.DataFrame([DEFAULT_CLAIM, late]))
    assert X.loc[1, "VehiclePrice"] > X.loc[0, "VehiclePrice"]
    assert X.loc[1, "claim_delay_weeks"] > 8          # Nov -> Jan wraps over the new year
    assert X.loc[1, "no_police_no_witness"] == 1 and X.loc[0, "no_police_no_witness"] == 0
    assert set(feature_names()) <= set(X.columns)
    assert "Sex" not in feature_names(protected=False)


def test_unseen_categories_become_missing():
    X = build_features(pd.DataFrame([DEFAULT_CLAIM]))
    cats = fit_categories(X)
    other = build_features(pd.DataFrame([{**DEFAULT_CLAIM, "Make": "Tesla", "VehiclePrice": "unknown band"}]))
    aligned = align_categories(other, cats)
    assert pd.isna(aligned.loc[0, "Make"]) and np.isnan(aligned.loc[0, "VehiclePrice"])


def test_delay_never_negative():
    assert claim_delay_weeks(["Mar"], [4], ["Mar"], [1])[0] == 0


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(size=5000)) < 0.05
    assert psi(ref, rng.normal(1.0, 1, size=5000)) > 0.25
    assert psi(["a"] * 90 + ["b"] * 10, ["a"] * 50 + ["b"] * 50, categorical=True) > 0.25
