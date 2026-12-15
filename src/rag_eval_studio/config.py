"""Application configuration using Pydantic Settings."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM provider configuration
    llm_provider: Literal["local", "openai", "gemini", "ollama"] = "local"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Retrieval & chunking defaults
    chunk_size: int = 450
    chunk_overlap: int = 80
    default_top_k: int = 4
    rrf_k: int = 60
    hybrid_alpha: float = 0.5  # Weight for dense vector vs BM25

    # Data paths
    project_root: Path = Path(__file__).resolve().parents[2]
    corpus_dir: Path = project_root / "data" / "corpus"
    eval_dataset_path: Path = project_root / "data" / "eval_dataset.json"

    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000


settings = Settings()
