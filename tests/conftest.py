"""Test configuration and fixtures for pytest."""

import pytest
import tempfile
import shutil
import os
from pathlib import Path
import numpy as np

@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)

@pytest.fixture
def sample_text():
    """Sample text for testing chunking and processing."""
    return """
    This is a sample SEC filing document. It contains multiple sections and paragraphs
    that will be used for testing the document processing functionality.
    
    BUSINESS OVERVIEW
    The company operates in multiple business segments including technology,
    healthcare, and financial services. Revenue for fiscal year 2023 was $100 billion.
    
    RISK FACTORS
    The company faces various risks including market volatility, regulatory changes,
    and competitive pressures. Cybersecurity risks are also a major concern.
    
    FINANCIAL PERFORMANCE
    Net income increased by 15% year-over-year. The company's debt-to-equity ratio
    improved from 0.5 to 0.4 during the reporting period.
    """

@pytest.fixture
def sample_chunks():
    """Sample text chunks for testing vector operations."""
    from src.chunking import TextChunk
    
    return [
        TextChunk(
            text="The company operates in technology and healthcare sectors.",
            start_char=0,
            end_char=58,
            chunk_id="test_doc_chunk_0",
            metadata={"document_id": "test_doc", "section": "business"}
        ),
        TextChunk(
            text="Revenue for fiscal year 2023 was $100 billion with 15% growth.",
            start_char=59,
            end_char=122,
            chunk_id="test_doc_chunk_1",
            metadata={"document_id": "test_doc", "section": "financial"}
        ),
        TextChunk(
            text="The company faces cybersecurity and regulatory risks.",
            start_char=123,
            end_char=176,
            chunk_id="test_doc_chunk_2",
            metadata={"document_id": "test_doc", "section": "risks"}
        )
    ]

@pytest.fixture
def sample_embeddings():
    """Sample embeddings for testing vector operations."""
    # Generate consistent random embeddings for testing
    np.random.seed(42)
    return [
        np.random.rand(384).astype(np.float32),
        np.random.rand(384).astype(np.float32),
        np.random.rand(384).astype(np.float32)
    ]

@pytest.fixture
def mock_openai_response():
    """Mock OpenAI API response for testing."""
    return {
        "choices": [{
            "message": {
                "content": "This is a mock response from the AI model for testing purposes."
            }
        }],
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 25,
            "total_tokens": 75
        }
    }

@pytest.fixture
def test_config():
    """Test configuration with temporary paths."""
    return {
        "chunk_size": 100,
        "chunk_overlap": 20,
        "embedding_model": "text-embedding-3-small",
        "llm_model": "gpt-4o-mini",
        "top_k": 3
    }

@pytest.fixture(scope="session")
def test_env():
    """Set up test environment variables."""
    # Store original values
    original_values = {}
    test_values = {
        "OPENAI_API_KEY": "test-key-12345",
        "CHUNK_SIZE": "100",
        "CHUNK_OVERLAP": "20",
        "TOP_K": "3"
    }
    
    # Set test values
    for key, value in test_values.items():
        original_values[key] = os.getenv(key)
        os.environ[key] = value
    
    yield
    
    # Restore original values
    for key, value in original_values.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture(autouse=True)
def isolated_data_directory(tmp_path, monkeypatch):
    from src.config import config

    monkeypatch.setattr(config, "vector_db_path", str(tmp_path / "vector_db"))
    monkeypatch.setattr(config, "processed_dir", str(tmp_path / "processed"))
    monkeypatch.setattr(config, "uploads_dir", str(tmp_path / "uploads"))
