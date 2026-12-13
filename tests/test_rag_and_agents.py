"""RAG and agent tests. The end-to-end test runs only when trained models exist (after the pipeline)."""
from pathlib import Path

import pytest
import yaml

from claimsense.agents.llm import LLM, Telemetry, _strip_json
from claimsense.config import MODELS, SAMPLES
from claimsense.rag.retriever import chunk_corpus


def test_corpus_chunks_are_citable_and_unique():
    chunks = chunk_corpus()
    ids = [c.id for c in chunks]
    assert len(chunks) >= 60 and len(set(ids)) == len(ids)
    assert {"PAP-2026", "SOP-TRIAGE-2026", "RCG-2026", "FIG-2026", "GOV-AI-2026"} == {c.doc_id for c in chunks}
    assert all(c.text and c.citation.count("§") == 1 for c in chunks)


def test_golden_set_only_references_existing_clauses():
    golden = yaml.safe_load((Path(__file__).parents[1] / "src/claimsense/evaluation/golden_retrieval.yaml").read_text())
    ids = {c.id for c in chunk_corpus()}
    assert len(golden) == 30
    assert all(set(g["relevant"]) <= ids for g in golden)


def test_rule_citations_exist_in_corpus():
    from claimsense.agents import tools

    ids = {c.id for c in chunk_corpus()}
    cites = {c for lo, hi, c in tools.BASE_RANGES.values()}
    for kw in ({}, {"covered": False}, {"fraud_flag": "REFER"}, {"mismatch": "x"}, {"n_flags": 3},
               {"confidence": 0.1, "damaged": False, "estimate": 9000, "delay_weeks": 9}):
        args = dict(covered=True, fraud_flag="CLEAR", mismatch=None, n_flags=0, confidence=0.9, damaged=True,
                    estimate=100, delay_weeks=0) | kw
        cites |= set(tools.route(**args)["citations"])
    assert cites <= ids


def test_offline_llm_uses_fallback_and_logs():
    llm = LLM(offline=True)
    tel = Telemetry()
    out = llm.generate("unit", "hello", None, lambda: {"answer": 42}, tel)
    assert out == {"answer": 42, "_degraded": True}
    assert tel.summary()["fallback_calls"] == 1


def test_json_extraction_from_text():
    assert _strip_json('Sure! ```json\n{"a": 1}\n```') == {"a": 1}
    assert _strip_json('result: {"b": [1, 2]} done') == {"b": [1, 2]}


@pytest.mark.skipif(not (MODELS / "damage_classifier.pt").exists() or not (MODELS / "fraud_model.joblib").exists()
                    or not (SAMPLES / "front_breakage.jpg").exists(), reason="trained models not present")
def test_end_to_end_claim_offline():
    from PIL import Image

    from claimsense.agents.graph import run_claim
    from claimsense.fraud.features import DEFAULT_CLAIM

    liability = {**DEFAULT_CLAIM, "BasePolicy": "Liability", "PolicyType": "Sedan - Liability"}
    st = run_claim(Image.open(SAMPLES / "front_breakage.jpg"), "I broke my front headlight.", liability,
                   LLM(offline=True))
    assert st["routing"]["route"] == "NOT_COVERED"
    assert [t["node"] for t in st["trace"]][:5] == ["intake", "damage", "fraud", "policy", "router"]
    assert st["judge"]["checks"]["route_matches_sop"] and st["judge"]["checks"]["no_fraud_language_to_customer"]
