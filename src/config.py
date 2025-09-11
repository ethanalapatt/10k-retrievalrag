"""Configuration management for the AI Research Copilot."""

import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Config:
    """Application configuration."""
    
    # API Keys
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    
    # Model Configuration
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    
    # Chunking Configuration
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    # Vector Store Configuration
    vector_db_path: str = os.getenv("VECTOR_DB_PATH", "data/vector_db")
    top_k: int = int(os.getenv("TOP_K", "5"))
    
    # File Paths
    uploads_dir: str = os.getenv("UPLOADS_DIR", "data/uploads")
    processed_dir: str = os.getenv("PROCESSED_DIR", "data/processed")
    
    # Validation
    def __post_init__(self):
        """Validate configuration after initialization."""
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        
        # Create directories if they don't exist
        os.makedirs(self.uploads_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        os.makedirs(self.vector_db_path, exist_ok=True)

# Global config instance
config = Config()