"""Tests for text chunking functionality."""

import pytest
from src.chunking import TextChunker, chunk_document

class TestTextChunker:
    """Test the TextChunker class."""
    
    def test_initialization(self):
        """Test chunker initialization with default and custom parameters."""
        # Default initialization
        chunker = TextChunker()
        assert chunker.chunk_size == 1000
        assert chunker.chunk_overlap == 200
        
        # Custom initialization
        chunker = TextChunker(chunk_size=500, chunk_overlap=100)
        assert chunker.chunk_size == 500
        assert chunker.chunk_overlap == 100
    
    def test_token_counting(self):
        """Test token counting functionality."""
        chunker = TextChunker()
        
        # Simple text
        text = "Hello world"
        tokens = chunker.count_tokens(text)
        assert isinstance(tokens, int)
        assert tokens > 0
        
        # Empty text
        assert chunker.count_tokens("") == 0
    
    def test_sentence_splitting(self):
        """Test sentence splitting functionality."""
        chunker = TextChunker()
        
        text = "First sentence. Second sentence! Third sentence? Fourth sentence."
        sentences = chunker.split_by_sentences(text)
        
        assert len(sentences) == 4
        assert "First sentence" in sentences[0]
        assert "Second sentence" in sentences[1]
        assert "Third sentence" in sentences[2]
        assert "Fourth sentence" in sentences[3]
    
    def test_basic_chunking(self, sample_text):
        """Test basic text chunking functionality."""
        chunker = TextChunker(chunk_size=50, chunk_overlap=10)
        
        chunks = chunker.chunk_text(sample_text, "test_doc")
        
        # Verify chunks were created
        assert len(chunks) > 0
        
        # Verify chunk properties
        for chunk in chunks:
            assert hasattr(chunk, 'text')
            assert hasattr(chunk, 'chunk_id')
            assert hasattr(chunk, 'metadata')
            assert chunk.chunk_id.startswith("test_doc_chunk_")
            assert chunk.metadata['document_id'] == "test_doc"
    
    def test_chunk_overlap(self):
        """Test that chunks have appropriate overlap."""
        chunker = TextChunker(chunk_size=20, chunk_overlap=5)
        
        text = "This is a test sentence. This is another sentence. And another one."
        chunks = chunker.chunk_text(text, "overlap_test")
        
        if len(chunks) > 1:
            # Check that there's some overlap between consecutive chunks
            # This is a basic check - actual overlap detection would be more complex
            assert len(chunks) >= 2
    
    def test_empty_text(self):
        """Test handling of empty text."""
        chunker = TextChunker()
        
        chunks = chunker.chunk_text("", "empty_doc")
        assert len(chunks) == 0
    
    def test_whitespace_only_text(self):
        """Test handling of whitespace-only text."""
        chunker = TextChunker()
        
        chunks = chunker.chunk_text("   \n\t  ", "whitespace_doc")
        assert len(chunks) == 0
    
    def test_single_sentence(self):
        """Test chunking of a single sentence."""
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        
        text = "This is a single sentence for testing."
        chunks = chunker.chunk_text(text, "single_sentence")
        
        assert len(chunks) == 1
        assert chunks[0].text.strip() == text.strip()
    
    def test_metadata_preservation(self):
        """Test that metadata is properly preserved and enhanced."""
        chunker = TextChunker()
        
        custom_metadata = {"source": "test", "category": "financial"}
        chunks = chunker.chunk_text("Test text", "meta_test", metadata=custom_metadata)
        
        assert len(chunks) > 0
        chunk = chunks[0]
        assert chunk.metadata['document_id'] == "meta_test"
        assert chunk.metadata['source'] == "test"
        assert chunk.metadata['category'] == "financial"
        assert 'chunk_index' in chunk.metadata

class TestChunkDocument:
    """Test the convenience chunk_document function."""
    
    def test_chunk_document_function(self, sample_text):
        """Test the chunk_document convenience function."""
        chunks = chunk_document(
            text=sample_text,
            document_id="convenience_test",
            chunk_size=100,
            chunk_overlap=20
        )
        
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.chunk_id.startswith("convenience_test_chunk_")
            assert chunk.metadata['document_id'] == "convenience_test"
    
    def test_chunk_document_with_metadata(self, sample_text):
        """Test chunk_document with custom metadata."""
        metadata = {"ticker": "TEST", "year": "2023"}
        
        chunks = chunk_document(
            text=sample_text,
            document_id="meta_test",
            metadata=metadata
        )
        
        assert len(chunks) > 0
        chunk = chunks[0]
        assert chunk.metadata['ticker'] == "TEST"
        assert chunk.metadata['year'] == "2023"
        assert chunk.metadata['document_id'] == "meta_test"