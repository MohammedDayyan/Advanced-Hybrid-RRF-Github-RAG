import json
import math
from app.rag_chain import answer_with_metrics
from app.retriever import HybridRRFOllamaRetriever


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = max(0, math.ceil(p * len(s)) - 1)
    return round(s[idx], 2)


def run_deterministic_eval(retriever: HybridRRFOllamaRetriever, cases: list[dict]) -> dict:
    latencies: list[float] = []
    total_in = 0
    total_out = 0
    total_cost = 0.0
    source_hits = 0

    for c in cases:
        res = answer_with_metrics(retriever, c["question"])
        latencies.append(res["total_latency_ms"])
        total_in += res["prompt_tokens"]
        total_out += res["completion_tokens"]
        total_cost += res["cost_usd"]
        expected = c.get("expected_source")
        if not expected or any(expected in s for s in res["sources"]):
            source_hits += 1

    n = max(1, len(cases))
    return {
        "cases": len(cases),
        "source_recall": round(source_hits / n, 3),
        "p50_latency_ms": percentile(latencies, 0.50),
        "p95_latency_ms": percentile(latencies, 0.95),
        "prompt_tokens": total_in,
        "completion_tokens": total_out,
        "total_cost_usd": round(total_cost, 8),
    }


if __name__ == "__main__":
    sample_cases = [{"question": "How is RRF computed?", "expected_source": "retriever.py"}]
    print(json.dumps(run_deterministic_eval(HybridRRFOllamaRetriever(documents=[]), sample_cases), indent=2))
