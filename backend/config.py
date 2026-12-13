import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    openrouter_api_key: str = ""
    cohere_api_key: str = ""
    app_env: str = "development"
    log_level: str = "INFO"
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    frontend_url: str = "https://hybridrag-gamma.vercel.app"
    chroma_persist_dir: str = "./chroma_db"
    database_url: str = "sqlite:///./rag.db"
    upload_dir: str = "./uploads"
    bm25_corpus_path: str = "./bm25_corpus.json"
    chunk_size: int = 700
    chunk_overlap: int = 100
    top_k_retrieval: int = 20
    top_k_rerank: int = 5
    llm_model: str = "google/gemini-2.5-flash"
    embedding_model: str = "openai/text-embedding-3-small"
    rerank_model: str = "rerank-english-v3.0"
    min_faithfulness_score: float = 0.80
    min_answer_relevancy_score: float = 0.75
    render_backend_url: str = "http://localhost:8000"
    use_remote_models: bool = False
    auto_generate_eval_dataset: bool = False


settings = Settings()

if settings.openrouter_api_key:
    os.environ.setdefault("OPENAI_API_KEY", settings.openrouter_api_key)
    os.environ.setdefault("OPENROUTER_API_KEY", settings.openrouter_api_key)
if settings.cohere_api_key:
    os.environ.setdefault("COHERE_API_KEY", settings.cohere_api_key)

# Force relative paths for persistent storage only in production (Render)
if settings.app_env == "production" or "RENDER" in os.environ or "/data" in settings.upload_dir:
    settings.chroma_persist_dir = "./data/chroma_db"
    settings.database_url = "sqlite:///./data/rag.db"
    settings.upload_dir = "./data/uploads"
    settings.bm25_corpus_path = "./data/bm25_corpus.json"
