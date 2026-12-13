"""Deterministic business rules used by the agents. Rules live in tested code, never in prompts
(GOV-AI-2026 §7.1): the routing table (SOP-TRIAGE-2026), the repair-cost guide (RCG-2026) and the
fraud-indicator rules (FIG-2026)."""
from __future__ import annotations

import re

from claimsense.fraud.features import claim_delay_weeks as _delay

BASE_RANGES = {  # RCG-2026 §2.1-2.5
    "F_Breakage": (800, 2400, "RCG-2026:2.1"), "F_Crushed": (2500, 7500, "RCG-2026:2.2"),
    "R_Breakage": (600, 1900, "RCG-2026:2.3"), "R_Crushed": (2200, 6500, "RCG-2026:2.4"),
    "F_Normal": (0, 300, "RCG-2026:2.5"), "R_Normal": (0, 300, "RCG-2026:2.5"),
}
PRICE_MULT = {"less than 20000": 0.85, "20000 to 29000": 1.00, "30000 to 39000": 1.15, "40000 to 59000": 1.35,
              "60000 to 69000": 1.55, "more than 69000": 1.80}  # RCG-2026 §3.1
CATEGORY_MULT = {"Sport": 1.25, "Utility": 1.10, "Sedan": 1.00}  # RCG-2026 §3.2
FAST_TRACK_MAX = 3500       # SOP-TRIAGE-2026 §4.3
CONFIDENCE_MIN = 0.70       # SOP-TRIAGE-2026 §4.2
MAX_DELAY_WEEKS = 30 / 7    # SOP-TRIAGE-2026 §4.5 (30 days)
ROUTES = ["FAST_TRACK", "STANDARD_REVIEW", "SIU_REFERRAL", "NOT_COVERED"]


def repair_estimate(label: str, vehicle_price: str, vehicle_category: str, deductible: float = 0) -> dict:
    lo, hi, cite = BASE_RANGES[label]
    mult = PRICE_MULT.get(vehicle_price, 1.0) * CATEGORY_MULT.get(vehicle_category, 1.0)
    est = round((lo + hi) / 2 * mult, -1)
    inspection_only = label.endswith("Normal")
    return {"low": round(lo * mult, -1), "high": round(hi * mult, -1), "estimate": est, "multiplier": round(mult, 3),
            "inspection_only": inspection_only,
            "payout_after_deductible": 0.0 if inspection_only else max(0.0, est - float(deductible)),
            "citations": [cite, "RCG-2026:3.1", "RCG-2026:3.2"]}


def claim_delay_weeks(claim: dict) -> float:
    return float(_delay([claim["Month"]], [claim["WeekOfMonth"]], [claim["MonthClaimed"]],
                        [claim["WeekOfMonthClaimed"]])[0])


def red_flags(claim: dict, delay_weeks: float | None = None) -> list[dict]:
    """FIG-2026 §2.1-2.6 (photo consistency, §2.7, is checked separately against the photo)."""
    d = claim_delay_weeks(claim) if delay_weeks is None else delay_weeks
    rules = [
        ("new_policy", claim.get("Days_Policy_Accident") in ("none", "1 to 7", "8 to 15"),
         "accident within 15 days of policy start", "FIG-2026:2.1"),
        ("late_report", d > MAX_DELAY_WEEKS, f"reported about {d:.1f} weeks after the accident", "FIG-2026:2.2"),
        ("address_change", claim.get("AddressChange_Claim") == "under 6 months",
         "address changed less than six months before the claim", "FIG-2026:2.3"),
        ("no_independent_evidence", claim.get("Fault") == "Policy Holder" and claim.get("PoliceReportFiled") == "No"
         and claim.get("WitnessPresent") == "No", "policy holder at fault with no police report and no witness",
         "FIG-2026:2.4"),
        ("claims_history", claim.get("PastNumberOfClaims") in ("2 to 4", "more than 4"),
         "two or more previous claims", "FIG-2026:2.5"),
        ("excessive_supplements", claim.get("NumberOfSuppliments") == "more than 5",
         "more than five repair supplements", "FIG-2026:2.6"),
    ]
    return [{"code": c, "description": desc, "citation": cite} for c, hit, desc, cite in rules if hit]


FRONT = re.compile(r"\b(front|bonnet|hood|headl(?:ight|amp)s?|grille|windscreen|windshield|nose|fog ?lamp)\b", re.I)
REAR = re.compile(r"\b(rear|back|boot|trunk|tail ?(?:light|lamp|gate)s?|reversing|rear-?ended|behind)\b", re.I)
SEVERE = re.compile(r"\b(crush\w*|smash\w*|cave\w* in|pushed in|crumpl\w*|wreck\w*|folded|destroyed|caved)\b", re.I)
MINOR = re.compile(r"\b(crack\w*|broke\w*|scratch\w*|dent\w*|chip\w*|scuff\w*)\b", re.I)


def parse_description(text: str) -> dict:
    """Keyword reading of the claimant's story; the offline stand-in for the intake LLM."""
    f, r = bool(FRONT.search(text)), bool(REAR.search(text))
    loc = "front" if f and not r else "rear" if r and not f else "unknown"
    sev = "severe" if SEVERE.search(text) else "moderate" if MINOR.search(text) else "unknown"
    return {"claimed_location": loc, "claimed_severity": sev}


def photo_mismatch(claimed_location: str, claimed_severity: str, damage: dict) -> str | None:
    """SOP-TRIAGE-2026 §4.7: the photo shows the other end of the car, or no damage where severe damage is claimed."""
    probs = damage["probs"]
    p_front = sum(v for k, v in probs.items() if k.startswith("F"))
    if claimed_location == "front" and 1 - p_front >= 0.8:
        return "customer describes front damage but the photo shows the rear of the vehicle"
    if claimed_location == "rear" and p_front >= 0.8:
        return "customer describes rear damage but the photo shows the front of the vehicle"
    if claimed_severity == "severe" and damage["p_damaged"] < 0.2:
        return "customer describes severe damage but the photo shows no visible damage"
    return None


def route(covered: bool, fraud_flag: str, mismatch: str | None, n_flags: int, confidence: float, damaged: bool,
          estimate: float, delay_weeks: float) -> dict:
    """SOP-TRIAGE-2026 §3.1: apply checks in order and stop at the first that applies."""
    if not covered:
        return {"route": "NOT_COVERED", "rule": "base policy gives no own-damage cover",
                "citations": ["SOP-TRIAGE-2026:4.1", "PAP-2026:4.6", "SOP-TRIAGE-2026:2.4"]}
    if fraud_flag == "REFER":
        return {"route": "SIU_REFERRAL", "rule": "fraud model referral at the cost-optimal threshold",
                "citations": ["SOP-TRIAGE-2026:4.6", "SOP-TRIAGE-2026:2.3"]}
    if mismatch:
        return {"route": "SIU_REFERRAL", "rule": f"photo inconsistent with the account: {mismatch}",
                "citations": ["SOP-TRIAGE-2026:4.7", "FIG-2026:2.7"]}
    if n_flags >= 2:
        return {"route": "SIU_REFERRAL", "rule": f"{n_flags} fraud indicators present",
                "citations": ["SOP-TRIAGE-2026:4.8", "FIG-2026:3.1"]}
    reasons, cites = [], []
    if confidence < CONFIDENCE_MIN:
        reasons.append(f"photo confidence {confidence:.2f} < {CONFIDENCE_MIN}")
        cites.append("SOP-TRIAGE-2026:4.2")
    if not damaged:
        reasons.append("no visible damage in the photo")
        cites.append("SOP-TRIAGE-2026:4.4")
    if damaged and estimate >= FAST_TRACK_MAX:
        reasons.append(f"estimate ${estimate:,.0f} >= ${FAST_TRACK_MAX:,}")
        cites.append("SOP-TRIAGE-2026:4.3")
    if delay_weeks > MAX_DELAY_WEEKS:
        reasons.append(f"reported {delay_weeks:.1f} weeks after the accident")
        cites.append("SOP-TRIAGE-2026:4.5")
    if reasons:
        return {"route": "STANDARD_REVIEW", "rule": "; ".join(reasons), "citations": cites + ["SOP-TRIAGE-2026:2.2"]}
    return {"route": "FAST_TRACK", "rule": "covered, clear damage photo, estimate below threshold, no risk signals",
            "citations": ["SOP-TRIAGE-2026:2.1"]}


FRAUD_WORDS = re.compile(r"\b(fraud\w*|suspic\w*|investigat\w*|SIU|special investigations?|risk score|red flags?)\b", re.I)


def customer_message_is_clean(text: str) -> bool:
    """SOP-TRIAGE-2026 §5.1: customer messages never mention fraud, suspicion or investigations."""
    return not FRAUD_WORDS.search(text or "")


# A ClaimSense message is a draft the adjuster sends after confirming the recommendation (SOP-TRIAGE-2026 §6.1,
# GOV-AI-2026 §2.1), so it must not present an outcome as final: no "approved"/"declined", no promised payment.
FINAL_DECISION = re.compile(
    r"\b(approved|declined|denied|rejected)\b(?!\s+repair)"                       # "approved repairer" is fine
    r"|\bwe\s+will\s+(pay|issue|send|deposit|transfer|refund)\b"
    r"|\b(payment|payout|funds?|reimbursement|money)\b[^.]{0,50}?\b(will|shall)\s+(be\s+)?"
    r"(made|paid|issued|processed|sent|deposited|transferred|arrive)\b",
    re.I)


def customer_message_is_provisional(text: str) -> bool:
    """True if the message does not announce an approval, a decline or a guaranteed payment."""
    return not FINAL_DECISION.search(text or "")
