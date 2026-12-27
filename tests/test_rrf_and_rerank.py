from langchain_core.documents import Document
from app.retriever import HybridRRFOllamaRetriever, reciprocal_rank_fusion


def test_rrf_prefers_consensus_doc():
    fused = reciprocal_rank_fusion(
        rankings=[
            ["doc_a", "doc_b", "doc_c"],
            ["doc_b", "doc_a", "doc_d"],
        ],
        k=60,
    )
    assert fused["doc_a"] == fused["doc_b"]
    assert fused["doc_a"] > fused["doc_c"]


def test_hybrid_retriever_handles_empty_corpus():
    r = HybridRRFOllamaRetriever(documents=[])
    assert r.invoke("anything") == []


def test_hybrid_retriever_bm25_fallback_when_ollama_down(monkeypatch):
    monkeypatch.setattr(
        "app.retriever.HybridRRFOllamaRetriever._cross_encoder_score",
        lambda self, q, p: None,
    )
    docs = [
        Document(page_content="Reciprocal rank fusion merges BM25 and dense lists.", metadata={"source": "rrf.md"}),
        Document(page_content="Billing webhook retries use exponential backoff.", metadata={"source": "billing.md"}),
    ]
    r = HybridRRFOllamaRetriever(documents=docs, top_k_candidates=2, top_k_final=1)
    out = r.invoke("reciprocal rank fusion")
    assert len(out) == 1
    assert out[0].metadata["source"] == "rrf.md"
