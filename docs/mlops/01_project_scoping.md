# 01 Project scoping

**Problem.** Every first notice of loss (FNOL) for an auto own-damage claim waits for an adjuster to look at the
photo, read the story, check coverage and decide the next step. Simple claims wait as long as risky ones.

**Users.** Desk adjusters (primary), SIU investigators (receive referrals), customers (receive the message).

**Decision supported.** Route each claim to FAST_TRACK, STANDARD_REVIEW, SIU_REFERRAL or NOT_COVERED, with a
cited rationale. A human always confirms (GOV-AI-2026 §2.1).

**Success metrics.**

| Level | Metric | Target |
|---|---|---|
| Damage model | test macro-F1 (6 classes) | >= 0.75 (gate) |
| Fraud model | test PR-AUC (prevalence 0.06) | >= 0.20 (gate), and lower expected cost than "pay all" / "investigate all" |
| Retrieval | Recall@4 on 30 golden questions | >= 0.70 |
| Agent workflow | route accuracy on golden scenarios | >= 0.80; judge pass rate reported |
| Operations | latency per claim, LLM calls, tokens, fallback rate | reported per release |

**Alternatives considered.** (1) One multimodal LLM prompt doing everything: simplest, but unmeasurable,
uncalibrated and inconsistent at applying thresholds. (2) Pure ML pipeline with no LLM: measurable, but cannot read
the story, interpret policy wording or explain decisions. (3) Free-form ReAct agent: flexible, but the order of
checks would vary between claims, which is unacceptable for a regulated process. **Chosen:** learned components +
deterministic SOP router + LLM agents with automatic grading.

**Constraints.** Zero budget (free tiers only), public data only, 8 GB laptop -> all heavy work on Colab/Actions.

**Risks.** Label noise in damage photos; historical (1994-96) claims data; LLM quota limits; fairness of
referrals. Mitigations are in documents 02, 09 and 11.
