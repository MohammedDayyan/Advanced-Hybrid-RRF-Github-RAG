import math
import re
from typing import Any
import httpx
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_ollama import OllamaEmbeddings
from rank_bm25 import BM25Okapi
from app.config import settings


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if (na and nb) else 0.0


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_key in enumerate(ranking, start=1):
            scores[doc_key] = scores.get(doc_key, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRRFOllamaRetriever(BaseRetriever):
    documents: list[Document] = []
    top_k_candidates: int = 12
    top_k_final: int = 4
    rrf_k: int = settings.rrf_k

    _bm25: BM25Okapi | None = None
    _doc_keys: list[str] = []
    _doc_map: dict[str, Document] = {}
    _doc_vectors: list[list[float]] = []
    _embedder: OllamaEmbeddings | None = None

    def model_post_init(self, __context: Any) -> None:
        self._embedder = OllamaEmbeddings(
            model=settings.ollama_embed_model,
            base_url=settings.ollama_base_url,
        )
        self.index_documents(self.documents)

    def index_documents(self, docs: list[Document]) -> None:
        self.documents = list(docs)
        self._doc_keys = []
        self._doc_map = {}
        corpus_tokens: list[list[str]] = []

        for i, d in enumerate(self.documents):
            key = f"{d.metadata.get('source', 'doc')}#{i}"
            self._doc_keys.append(key)
            self._doc_map[key] = d
            corpus_tokens.append(_tokenize(f"{key} {d.page_content}"))

        self._bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None
        if self.documents and self._embedder is not None:
            try:
                self._doc_vectors = self._embedder.embed_documents(
                    [d.page_content[:4000] for d in self.documents]
                )
            except Exception:
                self._doc_vectors = []

    def _cross_encoder_score(self, query: str, passage: str) -> float | None:
        prompt = (
            "Score how relevant the passage is to the query on a scale of 0.0 to 1.0. "
            "Reply with ONLY a single number.\n"
            f"Query: {query}\nPassage: {passage[:1500]}"
        )
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.post(
                    f"{settings.ollama_base_url.rstrip('/')}/api/generate",
                    json={
                        "model": settings.ollama_cross_encoder_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.0},
                    },
                )
                if resp.status_code != 200:
                    return None
                raw = resp.json().get("response", "").strip()
                m = re.search(r"0?\.\d+|1\.0|0|1", raw)
                return float(m.group(0)) if m else None
        except Exception:
            return None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        if not self.documents or self._bm25 is None:
            return []

        # 1. Lexical ranking (BM25)
        bm25_scores = self._bm25.get_scores(_tokenize(query))
        bm25_order = [
            self._doc_keys[i]
            for i in sorted(range(len(self._doc_keys)), key=lambda i: bm25_scores[i], reverse=True)[
                : self.top_k_candidates
            ]
        ]

        # 2. Bi-encoder dense ranking (Ollama embeddings)
        rankings = [bm25_order]
        if self._embedder is not None and len(self._doc_vectors) == len(self._doc_keys):
            try:
                q_vec = self._embedder.embed_query(query)
                dense_order = [
                    self._doc_keys[i]
                    for i in sorted(
                        range(len(self._doc_keys)),
                        key=lambda i: _cosine(q_vec, self._doc_vectors[i]),
                        reverse=True,
                    )[: self.top_k_candidates]
                ]
                rankings.append(dense_order)
            except Exception:
                pass

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = reciprocal_rank_fusion(rankings, k=self.rrf_k)
        merged_keys = sorted(rrf_scores.keys(), key=lambda k_: rrf_scores[k_], reverse=True)[
            : self.top_k_candidates
        ]

        # 4. Cross-encoder reranking via Ollama (with RRF fallback)
        rescored: list[tuple[float, Document]] = []
        for key in merged_keys:
            doc = self._doc_map[key]
            ce = self._cross_encoder_score(query, doc.page_content)
            final_score = ce if ce is not None else rrf_scores[key]
            meta = dict(doc.metadata)
            meta["rrf_score"] = round(rrf_scores[key], 6)
            meta["rerank_score"] = round(final_score, 6)
            rescored.append((final_score, Document(page_content=doc.page_content, metadata=meta)))

        rescored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in rescored[: self.top_k_final]]
