"""Stage 3: data contracts. The pipeline stops here if any check fails (Wilson, ch. on data quality)."""
from __future__ import annotations

import sys

import pandas as pd
import pandera.pandas as pa
from PIL import Image

from claimsense.config import DATA_PROCESSED, DATA_RAW, METRICS, params, quick_mode, write_json
from claimsense.data.download import CLASSES
from claimsense.data.prepare import DAYS, MONTHS

YES_NO = ["Yes", "No"]

CLAIMS_SCHEMA = pa.DataFrameSchema(
    {
        "Month": pa.Column(None, pa.Check.isin(MONTHS)),
        "MonthClaimed": pa.Column(None, pa.Check.isin(MONTHS)),
        "DayOfWeek": pa.Column(None, pa.Check.isin(DAYS)),
        "DayOfWeekClaimed": pa.Column(None, pa.Check.isin(DAYS)),
        "WeekOfMonth": pa.Column(int, pa.Check.in_range(1, 5)),
        "WeekOfMonthClaimed": pa.Column(int, pa.Check.in_range(1, 5)),
        "Age": pa.Column(float, pa.Check.in_range(16, 90), nullable=True),
        "Sex": pa.Column(None, pa.Check.isin(["Male", "Female"])),
        "Fault": pa.Column(None, pa.Check.isin(["Policy Holder", "Third Party"])),
        "BasePolicy": pa.Column(None, pa.Check.isin(["Liability", "Collision", "All Perils"])),
        "VehicleCategory": pa.Column(None, pa.Check.isin(["Sport", "Utility", "Sedan"])),
        "PoliceReportFiled": pa.Column(None, pa.Check.isin(YES_NO)),
        "WitnessPresent": pa.Column(None, pa.Check.isin(YES_NO)),
        "Deductible": pa.Column(int, pa.Check.isin([300, 400, 500, 700])),
        "DriverRating": pa.Column(int, pa.Check.in_range(1, 4)),
        "Year": pa.Column(int, pa.Check.in_range(1994, 1996)),
        "FraudFound_P": pa.Column(int, pa.Check.isin([0, 1])),
    },
    checks=[pa.Check(lambda d: 0.03 <= d["FraudFound_P"].mean() <= 0.10, error="fraud prevalence out of range")],
    strict=False,
)


def check_images() -> dict:
    df = pd.read_csv(DATA_PROCESSED / "images.csv")
    bad = []
    for path in df["path"]:
        try:
            with Image.open(DATA_RAW / path) as im:
                im.verify()
        except Exception:  # noqa: BLE001
            bad.append(path)
    spanning = int((df.groupby("group")["split"].nunique() > 1).sum())
    min_train = int(df[df.split == "train"]["label"].value_counts().reindex(CLASSES, fill_value=0).min())
    floor = 5 if quick_mode() else 150
    return {"undecodable": bad, "groups_spanning_splits": spanning, "min_train_class_count": min_train,
            "classes_present": sorted(df["label"].unique()) == sorted(CLASSES),
            "passed": not bad and spanning == 0 and min_train >= floor}


def check_claims() -> dict:
    out = {}
    for split in ("train", "val", "test"):
        df = pd.read_parquet(DATA_PROCESSED / f"claims_{split}.parquet")
        try:
            CLAIMS_SCHEMA.validate(df, lazy=True)
            out[split] = "ok"
        except pa.errors.SchemaErrors as e:
            out[split] = e.failure_cases.head(10).to_dict(orient="records")
    out["passed"] = all(v == "ok" for v in out.values())
    return out


def main():
    _ = params()
    report = {"images": check_images(), "claims": check_claims()}
    report["passed"] = report["images"]["passed"] and report["claims"]["passed"]
    write_json(METRICS / "data_validation.json", report)
    print("data validation passed:", report["passed"])
    if not report["passed"]:
        print(report)
        sys.exit(1)


if __name__ == "__main__":
    main()
