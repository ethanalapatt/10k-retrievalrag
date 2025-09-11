# Contributing to AI Research Copilot

Thank you for your interest in contributing to the AI Research Copilot! This document provides guidelines for contributing to the project.

## 🤝 How to Contribute

### Reporting Issues

1. **Search existing issues** first to avoid duplicates
2. **Use issue templates** when available
3. **Include details**:
   - Python version
   - Operating system
   - Error messages and stack traces
   - Steps to reproduce the issue
   - Expected vs actual behavior

### Suggesting Features

1. **Check existing feature requests** to avoid duplicates
2. **Describe the use case** clearly
3. **Explain the benefit** to other users
4. **Consider implementation complexity**

### Submitting Pull Requests

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Follow coding standards** (see below)
4. **Add tests** for new functionality
5. **Update documentation** as needed
6. **Commit with clear messages**
7. **Push to your fork** and create a pull request

## 📋 Development Setup

### Prerequisites

- Python 3.9+
- Git
- OpenAI API key (for full functionality)

### Local Development

```bash
# Clone your fork
git clone https://github.com/yourusername/ai-research-copilot.git
cd ai-research-copilot

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Development dependencies

# Copy environment template
cp .env.example .env
# Add your OpenAI API key to .env

# Run tests
python -m pytest tests/

# Start development server
streamlit run app.py
```

## 🏗️ Project Structure

```
retrievalrag/
├── src/                    # Core application modules
│   ├── config.py          # Configuration management
│   ├── ingest.py          # Document ingestion
│   ├── query.py           # RAG query engine
│   ├── vector_store.py    # Vector database operations
│   ├── embeddings.py      # Embedding generation
│   └── chunking.py        # Text chunking utilities
├── tests/                 # Test suite
├── docs/                  # Documentation
├── examples/              # Example files and demos
└── app.py                 # Streamlit frontend
```

## 📝 Coding Standards

### Python Style

- **Follow PEP 8** style guidelines
- **Use type hints** for function parameters and return values
- **Write docstrings** for all public functions and classes
- **Use meaningful variable names**
- **Keep functions focused** and under 50 lines when possible

### Code Quality Tools

```bash
# Format code
black src/ tests/ app.py

# Sort imports
isort src/ tests/ app.py

# Lint code
flake8 src/ tests/ app.py

# Type checking
mypy src/
```

### Example Code Style

```python
from typing import List, Dict, Any, Optional

def process_documents(
    file_paths: List[str], 
    metadata: Optional[Dict[str, Any]] = None
) -> List[str]:
    """
    Process multiple documents and return their IDs.
    
    Args:
        file_paths: List of paths to PDF files
        metadata: Optional metadata to attach to documents
        
    Returns:
        List of document IDs for processed documents
        
    Raises:
        ValueError: If file_paths is empty
        FileNotFoundError: If any file doesn't exist
    """
    if not file_paths:
        raise ValueError("file_paths cannot be empty")
    
    document_ids = []
    for file_path in file_paths:
        # Process each document...
        pass
    
    return document_ids
```

## 🧪 Testing Guidelines

### Test Structure

- **Unit tests**: Test individual functions and classes
- **Integration tests**: Test component interactions
- **End-to-end tests**: Test complete workflows

### Writing Tests

```python
import pytest
from src.chunking import TextChunker

def test_text_chunker_basic():
    """Test basic text chunking functionality."""
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    text = "This is a test document with multiple sentences."
    
    chunks = chunker.chunk_text(text, "test_doc")
    
    assert len(chunks) > 0
    assert all(chunk.text for chunk in chunks)
    assert all(chunk.chunk_id.startswith("test_doc") for chunk in chunks)

def test_text_chunker_empty_input():
    """Test chunker handles empty input gracefully."""
    chunker = TextChunker()
    
    chunks = chunker.chunk_text("", "empty_doc")
    
    assert len(chunks) == 0
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_chunking.py

# Run tests matching pattern
pytest -k "test_chunker"
```

## 📖 Documentation

### Docstring Format

Use Google-style docstrings:

```python
def search_documents(query: str, top_k: int = 5) -> List[SearchResult]:
    """
    Search for documents using semantic similarity.
    
    Args:
        query: Natural language search query
        top_k: Maximum number of results to return
        
    Returns:
        List of search results sorted by relevance score
        
    Raises:
        ValueError: If query is empty
        
    Examples:
        >>> results = search_documents("financial risks", top_k=3)
        >>> print(f"Found {len(results)} results")
    """
```

### README Updates

When adding features:
1. Update feature list in README.md
2. Add usage examples
3. Update installation instructions if needed
4. Include any new environment variables

## 🚀 Release Process

### Version Numbering

We use [Semantic Versioning](https://semver.org/):
- **MAJOR**: Breaking changes
- **MINOR**: New features (backward compatible)
- **PATCH**: Bug fixes (backward compatible)

### Release Checklist

1. Update version in `pyproject.toml`
2. Update CHANGELOG.md
3. Run full test suite
4. Update documentation
5. Create release tag
6. Update deployment documentation

## 🏷️ Commit Guidelines

### Commit Message Format

```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

### Types

- **feat**: New feature
- **fix**: Bug fix
- **docs**: Documentation changes
- **style**: Code style changes (formatting, etc.)
- **refactor**: Code refactoring
- **test**: Test additions or modifications
- **chore**: Maintenance tasks

### Examples

```
feat(query): add conversation history support

Add ability to maintain conversation context across multiple
queries within a session.

Closes #123
```

```
fix(vector-store): handle empty search results gracefully

Previously would crash with IndexError when no documents
were found. Now returns empty list as expected.
```

## 🌟 Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes for significant contributions
- Special mentions for first-time contributors

## 📞 Getting Help

- **Questions**: Open a GitHub Discussion
- **Bug Reports**: Create an Issue
- **Feature Requests**: Create an Issue with feature template
- **Security Issues**: Email maintainers directly

## 📜 Code of Conduct

- Be respectful and inclusive
- Welcome newcomers and help them learn
- Focus on constructive feedback
- Maintain professional communication
- Report any inappropriate behavior

Thank you for contributing to AI Research Copilot! 🎉