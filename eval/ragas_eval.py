from datasets import Dataset
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import evaluate
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
from app.config import settings


def run_ragas(rows: list[dict]) -> dict:
    """
    rows: [{"question": ..., "answer": ..., "contexts": [...], "ground_truth": ...}]
    """
    ds = Dataset.from_list(rows)
    judge_llm = ChatOllama(model=settings.ollama_judge_model, base_url=settings.ollama_base_url)
    judge_emb = OllamaEmbeddings(model=settings.ollama_embed_model, base_url=settings.ollama_base_url)

    result = evaluate(
        dataset=ds,
        metrics=[Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()],
        llm=judge_llm,
        embeddings=judge_emb,
    )
    return dict(result)
