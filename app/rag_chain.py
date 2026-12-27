import json
import time
import httpx
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from app.config import settings
from app.retriever import HybridRRFOllamaRetriever

def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1_000_000.0) * settings.groq_cost_in_per_1m + (
        completion_tokens / 1_000_000.0
    ) * settings.groq_cost_out_per_1m


def _groq_chat_call(inputs: dict) -> dict:
    prompt_text: str = inputs["prompt"]
    t0 = time.perf_counter()
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            f"{settings.groq_base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.groq_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.groq_model,
                "messages": [{"role": "user", "content": prompt_text}],
                "temperature": 0.1,
            },
        )
        resp.raise_for_status()
        data = resp.json()

    latency_ms = (time.perf_counter() - t0) * 1000.0
    answer = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    p_tok = int(usage.get("prompt_tokens", estimate_tokens(prompt_text)))
    c_tok = int(usage.get("completion_tokens", estimate_tokens(answer)))
    return {
        "answer": answer,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "cost_usd": estimate_cost_usd(p_tok, c_tok),
        "latency_ms": round(latency_ms, 2),
    }


def format_docs(docs: list[Document]) -> str:
    blocks = []
    for i, d in enumerate(docs):
        src = d.metadata.get("source", f"doc-{i}")
        blocks.append(f"[{src}]\n{d.page_content[:1800]}")
    return "\n\n---\n\n".join(blocks)


def build_rag_runnable():
    prompt = ChatPromptTemplate.from_template(
        "Answer strictly using the repository context below. Cite sources as [source].\n\n"
        "Context:\n{context}\n\nQuestion: {question}"
    )
    return (
        {
            "context": RunnableLambda(lambda x: format_docs(x["docs"])),
            "question": RunnableLambda(lambda x: x["question"]),
        }
        | prompt
        | RunnableLambda(lambda pv: {"prompt": pv.to_string()})
        | RunnableLambda(_groq_chat_call)
    )


def answer_with_metrics(retriever: HybridRRFOllamaRetriever, question: str) -> dict:
    t_ret = time.perf_counter()
    docs = retriever.invoke(question)
    retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

    chain = build_rag_runnable()
    llm_res = chain.invoke({"docs": docs, "question": question})
    return {
        "question": question,
        "answer": llm_res["answer"],
        "contexts": [d.page_content for d in docs],
        "sources": [d.metadata.get("source", "") for d in docs],
        "retrieval_ms": round(retrieval_ms, 2),
        "llm_latency_ms": llm_res["latency_ms"],
        "total_latency_ms": round(retrieval_ms + llm_res["latency_ms"], 2),
        "prompt_tokens": llm_res["prompt_tokens"],
        "completion_tokens": llm_res["completion_tokens"],
        "cost_usd": round(llm_res["cost_usd"], 8),
    }
