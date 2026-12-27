import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_base_url: str = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    groq_cost_in_per_1m: float = float(os.getenv("GROQ_COST_IN_PER_1M", "0.59"))
    groq_cost_out_per_1m: float = float(os.getenv("GROQ_COST_OUT_PER_1M", "0.79"))

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    ollama_cross_encoder_model: str = os.getenv(
        "OLLAMA_CROSS_ENCODER_MODEL", "bge-reranker-v2-m3"
    )
    ollama_judge_model: str = os.getenv("OLLAMA_JUDGE_MODEL", "qwen2.5:7b")

    github_token: str = os.getenv("GITHUB_TOKEN", "")
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    trace_db_path: str = os.getenv("TRACE_DB_PATH", "traces.db")


settings = Settings()
