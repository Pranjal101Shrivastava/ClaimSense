# 06 Testing strategy

| Layer | Tests | Runs |
|---|---|---|
| Business rules | every SOP routing branch and its order, cost multipliers, deductible, red-flag rules, customer-message filter (`tests/test_tools.py`) | every push |
| Data & features | near-duplicate grouping, cleaning, ordinal encoding, delay wrap-around, unseen categories, PSI (`tests/test_data_and_features.py`) | every push |
| RAG & agents | corpus chunk ids unique and citable, golden set references valid clauses, rule citations exist, offline LLM fallback, JSON extraction (`tests/test_rag_and_agents.py`) | every push |
| Data contracts | Pandera schema + image checks (`data/validate.py`) | every pipeline run |
| Pipeline smoke | whole pipeline in quick mode on CPU, then the end-to-end agent test | every push (`ci.yml`) |
| Model quality | retrieval recall floor in CI; promotion gate on vision/fraud floors and champion comparison | CI and CT |
| Agent quality | 24 golden scenarios: route accuracy, LLM judge, deterministic checks, latency/tokens | CT (offline) and on demand (live) |

Tests never call a paid or rate-limited API (`CLAIMSENSE_OFFLINE=1` in `tests/conftest.py`).
