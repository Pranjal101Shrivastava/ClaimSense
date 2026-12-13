"""Unit tests for the deterministic business rules (SOP routing, cost guide, fraud indicators)."""
import pytest

from claimsense.agents import tools
from claimsense.fraud.features import DEFAULT_CLAIM

CLEAR = dict(covered=True, fraud_flag="CLEAR", mismatch=None, n_flags=0, confidence=0.9, damaged=True,
             estimate=1500, delay_weeks=0.5)


def test_fast_track_when_everything_is_clear():
    assert tools.route(**CLEAR)["route"] == "FAST_TRACK"


@pytest.mark.parametrize("change,expected", [
    ({"covered": False, "fraud_flag": "REFER"}, "NOT_COVERED"),          # coverage is checked first
    ({"fraud_flag": "REFER"}, "SIU_REFERRAL"),
    ({"mismatch": "photo shows the front"}, "SIU_REFERRAL"),
    ({"n_flags": 2}, "SIU_REFERRAL"),
    ({"n_flags": 1}, "FAST_TRACK"),
    ({"confidence": 0.55}, "STANDARD_REVIEW"),
    ({"damaged": False}, "STANDARD_REVIEW"),
    ({"estimate": 3500}, "STANDARD_REVIEW"),
    ({"estimate": 3499}, "FAST_TRACK"),
    ({"delay_weeks": 5.0}, "STANDARD_REVIEW"),
])
def test_route_rules_follow_sop_order(change, expected):
    assert tools.route(**{**CLEAR, **change})["route"] == expected


def test_route_always_cites_the_sop():
    for change in ({}, {"covered": False}, {"fraud_flag": "REFER"}, {"estimate": 9000}):
        assert any(c.startswith("SOP-TRIAGE-2026") for c in tools.route(**{**CLEAR, **change})["citations"])


def test_repair_estimate_applies_multipliers_and_deductible():
    base = tools.repair_estimate("F_Breakage", "20000 to 29000", "Sedan", 400)
    sport = tools.repair_estimate("F_Breakage", "more than 69000", "Sport", 400)
    assert base["estimate"] == 1600 and base["payout_after_deductible"] == 1200
    assert sport["estimate"] == pytest.approx(1600 * 1.8 * 1.25, abs=10)
    assert tools.repair_estimate("R_Normal", "20000 to 29000", "Sedan", 400)["payout_after_deductible"] == 0


def test_red_flags_detect_risky_claims_only():
    assert tools.red_flags(DEFAULT_CLAIM) == []
    risky = {**DEFAULT_CLAIM, "Fault": "Policy Holder", "PoliceReportFiled": "No", "WitnessPresent": "No",
             "Days_Policy_Accident": "1 to 7", "AddressChange_Claim": "under 6 months", "MonthClaimed": "May"}
    codes = {f["code"] for f in tools.red_flags(risky)}
    assert {"new_policy", "address_change", "no_independent_evidence", "late_report"} <= codes


def test_photo_mismatch_and_description_parsing():
    front_photo = {"probs": {"F_Crushed": 0.9, "R_Crushed": 0.05, "F_Normal": 0.05}, "p_damaged": 0.95}
    parsed = tools.parse_description("Someone hit the back of my car and smashed the boot")
    assert parsed == {"claimed_location": "rear", "claimed_severity": "severe"}
    assert tools.photo_mismatch(parsed["claimed_location"], parsed["claimed_severity"], front_photo)
    assert tools.photo_mismatch("front", "severe", front_photo) is None


def test_customer_message_is_provisional():
    ok = ["Once an adjuster has confirmed the details, fast-track payments are usually made within 3 business days.",
          "You may use any approved repairer.", "An adjuster will review your claim within 10 business days."]
    bad = ["Your claim has been approved.", "Payment will be processed within 2 to 3 business days.",
           "We will pay $1,200 to your account.", "Unfortunately your claim is declined."]
    assert all(tools.customer_message_is_provisional(t) for t in ok)
    assert not any(tools.customer_message_is_provisional(t) for t in bad)


def test_customer_message_filter():
    assert tools.customer_message_is_clean("We will contact you within 10 business days.")
    assert not tools.customer_message_is_clean("Your claim was sent to our fraud team.")
    assert not tools.customer_message_is_clean("The SIU will review it.")
