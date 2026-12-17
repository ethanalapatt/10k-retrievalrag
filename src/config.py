"""Environment settings for AI Research Copilot."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "1000")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "200")))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "5")))
    vector_db_path: str = field(
        default_factory=lambda: os.getenv("VECTOR_DB_PATH", "data/vector_db")
    )
    uploads_dir: str = field(default_factory=lambda: os.getenv("UPLOADS_DIR", "data/uploads"))
    processed_dir: str = field(default_factory=lambda: os.getenv("PROCESSED_DIR", "data/processed"))

    def __post_init__(self):
        if not 0 <= self.chunk_overlap < self.chunk_size <= 8191:
            raise ValueError("Set 0 <= CHUNK_OVERLAP < CHUNK_SIZE <= 8191.")
        if self.top_k < 1:
            raise ValueError("TOP_K must be at least 1.")


config = Config()
