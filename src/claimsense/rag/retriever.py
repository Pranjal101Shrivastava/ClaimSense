"""Policy retrieval: heading-level chunks, BM25 + dense embeddings, fused with reciprocal-rank fusion.

Each numbered heading in a policy document is one citable clause, so a retrieved chunk maps directly
to a citation such as "PAP-2026 §4.6". BM25 is strong on exact terms (section numbers, amounts);
dense MiniLM embeddings are strong on paraphrases ("my policy only covers other people").
"""
from __future__ import annotations

import pickle
import re
from dataclasses import asdict, dataclass

import numpy as np

from claimsense.config import MODELS, POLICY_CORPUS, params

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of and or to in on for is are be by with as at it this that from any not no if".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


@dataclass
class Chunk:
    id: str        # e.g. "PAP-2026:4.6"
    doc_id: str
    section: str
    title: str
    text: str
    source: str

    @property
    def citation(self) -> str:
        return f"{self.doc_id} §{self.section}"


def chunk_corpus(max_chars: int | None = None) -> list[Chunk]:
    max_chars = max_chars or params()["rag"]["chunk_chars"]
    chunks = []
    for path in sorted(POLICY_CORPUS.glob("*.md")):
        text = path.read_text()
        doc_id = re.search(r"Document ID:\s*(\S+)", text).group(1)
        for m in re.finditer(r"^## (\d+(?:\.\d+)*) (.+?)\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S):
            section, title, body = m.group(1), m.group(2).strip(), " ".join(m.group(3).split())
            parts = [body] if len(body) <= 2 * max_chars else [body[i:i + max_chars] for i in range(0, len(body), max_chars)]
            for part in parts:
                chunks.append(Chunk(f"{doc_id}:{section}", doc_id, section, title, f"{title}. {part}", path.name))
    return chunks


class PolicyRetriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray | None = None, embed_model: str | None = None):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self.embed_model_name = embed_model or params()["rag"]["embed_model"]
        self._encoder = None
        self.embeddings = embeddings if embeddings is not None else self.encode([c.text for c in chunks])

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.embed_model_name, device="cpu")
        return self._encoder

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.encoder.encode(texts, normalize_embeddings=True, batch_size=32), dtype=np.float32)

    # each ranker returns chunk indices, best first
    def bm25_rank(self, query: str) -> list[int]:
        return list(np.argsort(-self.bm25.get_scores(tokenize(query))))

    def dense_rank(self, query: str) -> list[int]:
        return list(np.argsort(-(self.embeddings @ self.encode([query])[0])))

    def hybrid_rank(self, query: str) -> list[int]:
        rp = params()["rag"]
        k, w = rp["rrf_k"], rp["dense_weight"]
        score = np.zeros(len(self.chunks))
        for rank, i in enumerate(self.bm25_rank(query)):
            score[i] += (1 - w) / (k + rank + 1)
        for rank, i in enumerate(self.dense_rank(query)):
            score[i] += w / (k + rank + 1)
        return list(np.argsort(-score))

    def search(self, query: str, k: int | None = None, method: str = "hybrid") -> list[Chunk]:
        k = k or params()["rag"]["top_k"]
        ranker = {"bm25": self.bm25_rank, "dense": self.dense_rank, "hybrid": self.hybrid_rank}[method]
        seen, out = set(), []
        for i in ranker(query):
            c = self.chunks[i]
            if c.id not in seen:
                seen.add(c.id)
                out.append(c)
            if len(out) == k:
                break
        return out

    def get(self, chunk_id: str) -> Chunk | None:
        return next((c for c in self.chunks if c.id == chunk_id), None)

    def save(self, path=MODELS / "rag_index.pkl"):
        with open(path, "wb") as f:  # plain dicts, so unpickling never depends on module paths
            pickle.dump({"chunks": [asdict(c) for c in self.chunks], "embeddings": self.embeddings,
                         "embed_model": self.embed_model_name}, f)

    @classmethod
    def load(cls, path=MODELS / "rag_index.pkl") -> "PolicyRetriever":
        if not path.exists():
            return build_index()
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls([Chunk(**c) for c in d["chunks"]], d["embeddings"], d["embed_model"])


def build_index() -> PolicyRetriever:
    r = PolicyRetriever(chunk_corpus())
    r.save()
    print(f"indexed {len(r.chunks)} chunks from {len({c.doc_id for c in r.chunks})} documents")
    return r


if __name__ == "__main__":
    build_index()
