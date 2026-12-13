"""The ClaimSense multi-agent workflow as a LangGraph state machine.

intake (Gemini, multimodal) -> damage (CNN + cost tool) -> fraud (LightGBM + Isolation Forest + rules)
-> policy (hybrid RAG + Gemini) -> router (deterministic SOP) -> [investigator if SIU] -> adjuster (Gemini)
-> judge (Gemini rubric + deterministic checks) -> back to adjuster once if the draft fails, else END.

A fixed graph rather than a free-form ReAct agent: claims handling is regulated, so the sequence of
checks must be auditable and identical for every claim. LLMs are used where judgement on language and
images helps; routing thresholds and money are computed in code (tools.py).
"""
from __future__ import annotations

import operator
import time
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from claimsense.agents import tools
from claimsense.agents.llm import LLM, B, N, S, Telemetry, arr, enum, obj
from claimsense.config import MODELS, params

_cache: dict[str, Any] = {}


def damage_model():
    if "damage" not in _cache:
        from claimsense.vision.model import DamagePredictor

        _cache["damage"] = DamagePredictor(MODELS / "damage_classifier.pt", device="cpu")
    return _cache["damage"]


def fraud_model():
    if "fraud" not in _cache:
        from claimsense.fraud.scorer import FraudScorer

        _cache["fraud"] = FraudScorer()
    return _cache["fraud"]


def retriever():
    if "rag" not in _cache:
        from claimsense.rag.retriever import PolicyRetriever

        _cache["rag"] = PolicyRetriever.load()
    return _cache["rag"]


class ClaimState(TypedDict, total=False):
    image: Any
    description: str
    claim: dict
    intake: dict
    damage: dict
    fraud: dict
    policy: dict
    routing: dict
    investigation: dict
    decision: dict
    judge: dict
    revisions: int
    trace: Annotated[list, operator.add]


INTAKE = obj({"claimed_location": enum("front", "rear", "unknown"),
              "claimed_severity": enum("minor", "moderate", "severe", "unknown"),
              "incident_summary": S, "photo_location": enum("front", "rear", "unclear"),
              "photo_damage_visible": B, "photo_observations": S, "consistency_note": S})
COVERAGE = obj({"covered": B, "coverage_part": S, "reasoning": S, "citations": arr(S)})
INVESTIGATION = obj({"verification_steps": arr(S), "evidence_to_request": arr(S), "handoff_note": S,
                     "citations": arr(S)})
DECISION = obj({"recommended_route": enum(*tools.ROUTES), "rationale": arr(S), "customer_message": S,
                "next_actions": arr(S), "citations": arr(S)})
JUDGE = obj({"groundedness": N, "policy_compliance": N, "citation_quality": N, "completeness": N,
             "customer_tone": N, "feedback": S})
JUDGE_DIMS = ["groundedness", "policy_compliance", "citation_quality", "completeness", "customer_tone"]


def _clauses(ids, r) -> str:
    out = []
    for i in ids:
        c = r.get(i)
        if c:
            out.append(f"[{c.id}] {c.text}")
    return "\n".join(out)


def build_graph(llm: LLM, tel: Telemetry):
    ap = params()["agents"]

    def traced(name, fn):
        def wrapper(state):
            t0 = time.time()
            out = fn(state)
            out["trace"] = [{"node": name, "seconds": round(time.time() - t0, 3)}]
            return out
        return wrapper

    def intake(state):
        desc = state["description"]
        kw = tools.parse_description(desc)

        def fb():
            return {**kw, "incident_summary": desc[:200], "photo_location": "unclear", "photo_damage_visible": True,
                    "photo_observations": "not available offline", "consistency_note": "not checked offline"}

        prompt = ("You are the intake agent of an auto-insurance claims team. Read the claimant's description and "
                  "look at the photo. Report what the claimant says (location and severity of damage, a one-sentence "
                  "summary) and, independently, what the photo shows (front or rear of the car, whether damage is "
                  "visible, short observations). Say whether the photo is consistent with the description. Do not "
                  "speculate about fraud.\n\nClaimant description:\n" + desc)
        out = llm.generate("intake", prompt, INTAKE, fb, tel, image=state["image"])
        return {"intake": out}

    def damage(state):
        dm = damage_model()
        pred = dm.predict(state["image"])
        c = state["claim"]
        est = tools.repair_estimate(pred["label"], c["VehiclePrice"], c["VehicleCategory"], c["Deductible"])
        it = state["intake"]
        mismatch = tools.photo_mismatch(it.get("claimed_location", "unknown"), it.get("claimed_severity", "unknown"),
                                        pred)
        return {"damage": {**pred, "estimate": est, "mismatch": mismatch,
                           "damaged": pred["p_damaged"] >= 0.5}}

    def fraud(state):
        c = state["claim"]
        delay = tools.claim_delay_weeks(c)
        return {"fraud": {**fraud_model().score(c), "red_flags": tools.red_flags(c, delay), "delay_weeks": delay}}

    def policy(state):
        c, d, r = state["claim"], state["damage"], retriever()
        base = c["BasePolicy"]
        part = {"Liability": "PAP-2026:2.1", "Collision": "PAP-2026:2.2", "All Perils": "PAP-2026:2.3"}[base]
        q = (f"{base} policy own damage claim, {d['pretty'].lower()} damage, deductible {c['Deductible']}. "
             f"{state['description']}")
        hits = [h.id for h in r.search(q)]
        must = [part, "PAP-2026:3.1"] + (["PAP-2026:4.6"] if base == "Liability" else [])
        ids = list(dict.fromkeys(must + hits))
        rule_covered = base != "Liability"

        def fb():
            return {"covered": rule_covered, "coverage_part": base, "reasoning": (
                f"The {base} base policy " + ("covers" if rule_covered else "does not cover") +
                " direct damage to the insured vehicle."), "citations": [part] + ([] if rule_covered else ["PAP-2026:4.6"])}

        prompt = ("You are the coverage agent. Using ONLY the policy clauses below, decide whether this own-damage "
                  "claim is covered and which coverage part applies. Cite clause ids exactly as written in brackets; "
                  "cite nothing else.\n\n"
                  f"Base policy: {base}. Policy type: {c['PolicyType']}. Damage seen: {d['pretty']}. "
                  f"Claimant: {state['description']}\n\nClauses:\n{_clauses(ids, r)}")
        out = llm.generate("policy", prompt, COVERAGE, fb, tel)
        out["citations"] = [x for x in out.get("citations", []) if x in ids]
        return {"policy": {**out, "retrieved": ids, "rule_covered": rule_covered,
                           "agrees_with_rule": bool(out.get("covered")) == rule_covered}}

    def router(state):
        d, f, p = state["damage"], state["fraud"], state["policy"]
        res = tools.route(p["rule_covered"], f["flag"], d["mismatch"], len(f["red_flags"]), d["confidence"],
                          d["damaged"], d["estimate"]["estimate"], f["delay_weeks"])
        return {"routing": res}

    def investigator(state):
        f, r = state["fraud"], retriever()
        ids = ["FIG-2026:5.1", "FIG-2026:5.2"] + [x["citation"] for x in f["red_flags"]]
        ids = list(dict.fromkeys(ids))

        def fb():
            return {"verification_steps": ["Request photos of the damaged area from several angles",
                                           "Verify the accident date and location with the police or witnesses",
                                           "Arrange a vehicle inspection before repairs"],
                    "evidence_to_request": ["repair quote", "dashcam footage if available"],
                    "handoff_note": f"Referral reason: {state['routing']['rule']}.", "citations": ["FIG-2026:5.2"]}

        prompt = ("You are the investigation agent preparing a hand-off note for the Special Investigations Unit. "
                  "Propose concrete verification steps and the evidence to request, based ONLY on the guide clauses "
                  "below. Never use age, sex or marital status as reasons. Cite clause ids in brackets as written.\n\n"
                  f"Referral rule: {state['routing']['rule']}\nRed flags: {[x['description'] for x in f['red_flags']]}\n"
                  f"Fraud probability: {f['probability']:.3f} (threshold {f['threshold']:.3f}); top model factors: "
                  f"{[x['readable'] + ' ' + x['direction'] for x in f['top_factors']]}\n"
                  f"Photo check: {state['damage']['mismatch'] or 'consistent'}\n\nClauses:\n{_clauses(ids, r)}")
        out = llm.generate("investigator", prompt, INVESTIGATION, fb, tel)
        out["citations"] = [x for x in out.get("citations", []) if x in ids]
        return {"investigation": out}

    def allowed_citations(state) -> list[str]:
        ids = set(state["policy"]["retrieved"]) | set(state["routing"]["citations"])
        ids |= set(state["damage"]["estimate"]["citations"])
        ids |= {x["citation"] for x in state["fraud"]["red_flags"]}
        if state.get("investigation"):
            ids |= set(state["investigation"].get("citations", []))
        return sorted(ids)

    def adjuster(state):
        rt, d, f, p, c = state["routing"], state["damage"], state["fraud"], state["policy"], state["claim"]
        allowed = allowed_citations(state)
        est = d["estimate"]
        payout = est["payout_after_deductible"] if rt["route"] == "FAST_TRACK" else None
        prev = state.get("judge")
        feedback = (prev.get("feedback") or "improve the draft") if prev and not prev["passed"] else None

        def fb():
            msgs = {"FAST_TRACK": f"Thank you for your claim. It qualifies for our fast-track process. Based on the "
                                  f"photo we estimate repairs at about ${est['estimate']:,.0f}; after your "
                                  f"${c['Deductible']} deductible that would mean a payment of about "
                                  f"${payout or 0:,.0f}. Once an adjuster has confirmed the details, fast-track "
                                  f"payments are usually made within 3 business days.",
                    "STANDARD_REVIEW": "Thank you for your claim. An adjuster will review it in full and may contact "
                                       "you for more photos or a repair quote. We aim to finish within 10 business days.",
                    "SIU_REFERRAL": "Thank you for your claim. We need to complete some additional verification "
                                    "before we can continue, and a member of our team will contact you shortly. This "
                                    "can take up to 30 days.",
                    "NOT_COVERED": "Thank you for your claim. Your policy appears to be liability-only, which covers "
                                   "damage you cause to others but not repairs to your own vehicle (policy section "
                                   "4.6). An adjuster will confirm this and contact you. If another driver caused the "
                                   "accident, we can help you claim from their insurer."}
            return {"recommended_route": rt["route"],
                    "rationale": [f"Route {rt['route']}: {rt['rule']}.",
                                  f"Photo: {d['pretty']} (confidence {d['confidence']:.2f}); estimate "
                                  f"${est['estimate']:,.0f}.",
                                  f"Fraud model: {f['flag']} (p={f['probability']:.3f}); red flags: "
                                  f"{len(f['red_flags'])}.",
                                  f"Coverage: {p.get('reasoning', '')}"],
                    "customer_message": msgs[rt["route"]],
                    "next_actions": ["Adjuster confirms the recommendation"] +
                                    (["Hand off to SIU with the investigation note"] if rt["route"] == "SIU_REFERRAL" else []),
                    "citations": rt["citations"] + est["citations"][:1]}

        r = retriever()
        prompt = ("You are the adjuster agent. Write the recommendation for a human adjuster. The route below was "
                  "decided by the company's standard operating procedure: repeat it exactly as recommended_route, do "
                  "not change it. Give at least three rationale points grounded in the findings, a short, polite "
                  "customer message with next steps and timelines (never mention fraud, suspicion, investigation, "
                  "risk scores or red flags to the customer), next actions for staff, and cite only clause ids from "
                  "the allowed list. The customer message is a draft that is sent only after a licensed adjuster "
                  "confirms the recommendation, so it must stay provisional: never say the claim is approved, "
                  "declined, denied or accepted, and never promise that a payment will be made or on a date; say "
                  "what is expected once an adjuster has confirmed (e.g. 'fast-track payments are usually made "
                  "within 3 business days of confirmation').\n\n"
                  f"Route: {rt['route']} because {rt['rule']}\n"
                  f"Damage: {d['pretty']} (confidence {d['confidence']:.2f}); repair estimate ${est['estimate']:,.0f} "
                  f"(range ${est['low']:,.0f}-${est['high']:,.0f}); deductible ${c['Deductible']}; "
                  + (f"payout if approved ${payout:,.0f}\n" if payout is not None else "no payout until review\n") +
                  f"Photo check: {d['mismatch'] or 'consistent with the description'}\n"
                  f"Intake: {state['intake'].get('incident_summary', '')}\n"
                  f"Coverage: {p.get('reasoning', '')}\n"
                  f"Fraud model: {f['flag']} (p={f['probability']:.3f}); red flags: "
                  f"{[x['description'] for x in f['red_flags']]}\n"
                  + (f"Investigation plan: {state['investigation'].get('verification_steps')}\n"
                     if state.get("investigation") else "")
                  + (f"\nA reviewer rejected your previous draft. Fix this: {feedback}\n" if feedback else "")
                  + f"\nAllowed clause ids: {allowed}\nClause text:\n{_clauses(allowed, r)}")
        out = llm.generate("adjuster", prompt, DECISION, fb, tel)
        out["citations"] = list(out.get("citations", []))
        out["payout"] = payout
        return {"decision": out, "revisions": state.get("revisions", 0) + (1 if feedback else 0)}

    def judge(state):
        dec, rt = state["decision"], state["routing"]
        allowed = set(allowed_citations(state))
        checks = {"route_matches_sop": dec.get("recommended_route") == rt["route"],
                  "citations_valid": bool(dec.get("citations")) and set(dec["citations"]) <= allowed,
                  "no_fraud_language_to_customer": tools.customer_message_is_clean(dec.get("customer_message", "")),
                  "customer_message_provisional": tools.customer_message_is_provisional(dec.get("customer_message", "")),
                  "rationale_min_points": len(dec.get("rationale", [])) >= 3}

        def fb():
            base = 4.0 if all(checks.values()) else 2.5
            return {"groundedness": base, "policy_compliance": 5.0 if checks["route_matches_sop"] else 1.0,
                    "citation_quality": 4.0 if checks["citations_valid"] else 2.0,
                    "completeness": 4.0 if checks["rationale_min_points"] else 2.0,
                    "customer_tone": 4.0 if (checks["no_fraud_language_to_customer"]
                                             and checks["customer_message_provisional"]) else 1.0,
                    "feedback": "; ".join(k for k, v in checks.items() if not v) or "heuristic judge: checks passed"}

        prompt = ("You are a strict quality reviewer for insurance claim recommendations. Score the draft from 1 "
                  "(poor) to 5 (excellent) on: groundedness (every statement is supported by the findings), "
                  "policy_compliance (follows the SOP route and rules), citation_quality (cites the right clauses), "
                  "completeness (rationale, customer next steps, staff actions), customer_tone (clear, polite, no "
                  "fraud language, and provisional: it must not announce approval, a decline or a guaranteed payment "
                  "before an adjuster confirms). Give one sentence of actionable feedback.\n\n"
                  f"Findings: route {rt['route']} because {rt['rule']}; damage {state['damage']['pretty']} "
                  f"(confidence {state['damage']['confidence']:.2f}); estimate "
                  f"${state['damage']['estimate']['estimate']:,.0f}; coverage: {state['policy'].get('reasoning', '')}\n"
                  f"Allowed citations: {sorted(allowed)}\n\nDraft:\n{ {k: dec.get(k) for k in DECISION['properties']} }")
        out = llm.generate("judge", prompt, JUDGE, fb, tel)
        scores = {k: float(min(5, max(1, out.get(k, 1)))) for k in JUDGE_DIMS}
        overall = sum(scores.values()) / len(scores)
        passed = overall >= ap["judge_pass_threshold"] and all(checks.values())
        return {"judge": {**scores, "overall": round(overall, 3), "checks": checks, "passed": passed,
                          "feedback": out.get("feedback", ""), "_degraded": out.get("_degraded", False)}}

    g = StateGraph(ClaimState)
    for name, fn in [("intake", intake), ("damage", damage), ("fraud", fraud), ("policy", policy), ("router", router),
                     ("investigator", investigator), ("adjuster", adjuster), ("judge", judge)]:
        g.add_node(name, traced(name, fn))
    g.add_edge(START, "intake")
    g.add_edge("intake", "damage")
    g.add_edge("damage", "fraud")
    g.add_edge("fraud", "policy")
    g.add_edge("policy", "router")
    g.add_conditional_edges("router", lambda s: "investigator" if s["routing"]["route"] == "SIU_REFERRAL" else "adjuster",
                            {"investigator": "investigator", "adjuster": "adjuster"})
    g.add_edge("investigator", "adjuster")
    g.add_edge("adjuster", "judge")
    g.add_conditional_edges(
        "judge",
        lambda s: "adjuster" if (not s["judge"]["passed"] and s.get("revisions", 0) < ap["max_revisions"]) else END,
        {"adjuster": "adjuster", END: END})
    return g.compile()


def run_claim(image, description: str, claim: dict, llm: LLM | None = None) -> dict:
    llm = llm or LLM()
    tel = Telemetry()
    graph = build_graph(llm, tel)
    t0 = time.time()
    state = graph.invoke({"image": image, "description": description, "claim": claim, "revisions": 0, "trace": []})
    state.pop("image", None)
    state["telemetry"] = {**tel.summary(), "run_id": tel.run_id, "mode": llm.mode,
                          "latency_s": round(time.time() - t0, 2)}
    return state
