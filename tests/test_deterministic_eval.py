from langchain_core.documents import Document
from app.rag_chain import estimate_cost_usd
from app.retriever import HybridRRFOllamaRetriever
from eval.deterministic_eval import run_deterministic_eval


def test_cost_calculation():
    cost = estimate_cost_usd(1_000_000, 500_000)
    assert cost > 0


def test_deterministic_eval_gates(monkeypatch):
    docs = [Document(page_content="Auth uses short-lived JWT tokens.", metadata={"source": "auth.md"})]
    r = HybridRRFOllamaRetriever(documents=docs)

    monkeypatch.setattr(
        "eval.deterministic_eval.answer_with_metrics",
        lambda ret, q: {
            "question": q,
            "answer": "JWT",
            "contexts": ["Auth uses short-lived JWT tokens."],
            "sources": ["auth.md"],
            "retrieval_ms": 12.0,
            "llm_latency_ms": 180.0,
            "total_latency_ms": 192.0,
            "prompt_tokens": 120,
            "completion_tokens": 20,
            "cost_usd": 0.0001,
        },
    )

    summary = run_deterministic_eval(r, [{"question": "How does auth work?", "expected_source": "auth.md"}])
    assert summary["source_recall"] == 1.0
    assert summary["p95_latency_ms"] <= 500.0
    assert summary["prompt_tokens"] == 120
