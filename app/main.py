import uuid
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.documents import Document
from app.github_loader import fetch_repo_documents
from app.rag_chain import answer_with_metrics
from app.retriever import HybridRRFOllamaRetriever
from app.tracing import init_trace_db, trace_span
from contextlib import asynccontextmanager

@asynccontextmanager
async def on_startup(app: FastAPI):
    init_trace_db()
    yield

app = FastAPI(title="Advanced Hybrid RRF + GitHub RAG",lifespan=on_startup)
retriever = HybridRRFOllamaRetriever(documents=[])


class GitHubIngestReq(BaseModel):
    owner: str
    repo: str
    ref: str = "main"
    max_files: int = 30


class LocalDocIngestReq(BaseModel):
    docs: list[dict]


class QueryReq(BaseModel):
    question: str

'''
@app.on_event("startup")
def on_startup() -> None:
    init_trace_db()
'''

@app.post("/ingest/github")
def ingest_github(req: GitHubIngestReq) -> dict:
    tid = uuid.uuid4().hex[:12]
    with trace_span("ingest_github", trace_id=tid, metadata={"repo": f"{req.owner}/{req.repo}"}):
        docs = fetch_repo_documents(req.owner, req.repo, ref=req.ref, max_files=req.max_files)
        retriever.index_documents(list(retriever.documents) + docs)
    return {"trace_id": tid, "ingested_docs": len(docs), "total_docs": len(retriever.documents)}


@app.post("/ingest/docs")
def ingest_docs(req: LocalDocIngestReq) -> dict:
    docs = [Document(page_content=d["text"], metadata=d.get("metadata", {})) for d in req.docs]
    retriever.index_documents(list(retriever.documents) + docs)
    return {"total_docs": len(retriever.documents)}


@app.post("/query")
def query(req: QueryReq) -> dict:
    tid = uuid.uuid4().hex[:12]
    with trace_span("rag_query", trace_id=tid, metadata={"question": req.question}) as meta:
        res = answer_with_metrics(retriever, req.question)
        meta.update(
            {
                "cost_usd": res["cost_usd"],
                "total_latency_ms": res["total_latency_ms"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
            }
        )
    res["trace_id"] = tid
    return res
