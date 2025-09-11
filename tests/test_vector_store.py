"""Tests for vector store functionality."""

import pytest
import numpy as np
import tempfile
import os
from src.vector_store import FAISSVectorStore, VectorStoreManager, SearchResult

class TestFAISSVectorStore:
    """Test the FAISS vector store implementation."""
    
    def test_initialization(self, temp_dir):
        """Test vector store initialization."""
        store = FAISSVectorStore(dimension=384, index_path=os.path.join(temp_dir, "test_index"))
        
        assert store.dimension == 384
        assert store.get_document_count() == 0
        assert len(store.get_document_ids()) == 0
    
    def test_add_documents(self, sample_chunks, sample_embeddings, temp_dir):
        """Test adding documents to the vector store."""
        store = FAISSVectorStore(dimension=384, index_path=os.path.join(temp_dir, "test_index"))
        
        # Add documents
        store.add_documents(sample_chunks, sample_embeddings)
        
        # Verify documents were added
        assert store.get_document_count() == len(sample_chunks)
        assert "test_doc" in store.get_document_ids()
    
    def test_search(self, sample_chunks, sample_embeddings, temp_dir):
        """Test searching the vector store."""
        store = FAISSVectorStore(dimension=384, index_path=os.path.join(temp_dir, "test_index"))
        
        # Add documents
        store.add_documents(sample_chunks, sample_embeddings)
        
        # Create query embedding
        query_embedding = np.random.rand(384).astype(np.float32)
        
        # Search
        results = store.search(query_embedding, top_k=2)
        
        # Verify results
        assert len(results) == 2
        assert all(isinstance(result, SearchResult) for result in results)
        assert all(hasattr(result, 'score') for result in results)
        assert all(hasattr(result, 'text') for result in results)
        assert all(hasattr(result, 'chunk_id') for result in results)
    
    def test_search_empty_store(self, temp_dir):
        """Test searching an empty vector store."""
        store = FAISSVectorStore(dimension=384, index_path=os.path.join(temp_dir, "empty_index"))
        
        query_embedding = np.random.rand(384).astype(np.float32)
        results = store.search(query_embedding, top_k=5)
        
        assert len(results) == 0
    
    def test_delete_document(self, sample_chunks, sample_embeddings, temp_dir):
        """Test deleting documents from the vector store."""
        store = FAISSVectorStore(dimension=384, index_path=os.path.join(temp_dir, "delete_test"))
        
        # Add documents
        store.add_documents(sample_chunks, sample_embeddings)
        initial_count = store.get_document_count()
        
        # Delete document
        deleted_count = store.delete_document("test_doc")
        
        # Verify deletion
        assert deleted_count == initial_count
        assert store.get_document_count() == 0
        assert "test_doc" not in store.get_document_ids()
    
    def test_delete_nonexistent_document(self, sample_chunks, sample_embeddings, temp_dir):
        """Test deleting a document that doesn't exist."""
        store = FAISSVectorStore(dimension=384, index_path=os.path.join(temp_dir, "delete_test"))
        
        # Add documents
        store.add_documents(sample_chunks, sample_embeddings)
        
        # Try to delete non-existent document
        deleted_count = store.delete_document("nonexistent_doc")
        
        # Verify no documents were deleted
        assert deleted_count == 0
        assert store.get_document_count() == len(sample_chunks)
    
    def test_save_and_load_index(self, sample_chunks, sample_embeddings, temp_dir):
        """Test saving and loading the vector store index."""
        index_path = os.path.join(temp_dir, "save_load_test")
        
        # Create store and add documents
        store1 = FAISSVectorStore(dimension=384, index_path=index_path)
        store1.add_documents(sample_chunks, sample_embeddings)
        initial_count = store1.get_document_count()
        
        # Save index
        store1.save_index()
        
        # Create new store and load index
        store2 = FAISSVectorStore(dimension=384, index_path=index_path)
        
        # Verify loaded data
        assert store2.get_document_count() == initial_count
        assert store2.get_document_ids() == store1.get_document_ids()
        
        # Test search works after loading
        query_embedding = np.random.rand(384).astype(np.float32)
        results = store2.search(query_embedding, top_k=2)
        assert len(results) > 0
    
    def test_dimension_mismatch(self, sample_chunks, temp_dir):
        """Test handling of embedding dimension mismatch."""
        store = FAISSVectorStore(dimension=384, index_path=os.path.join(temp_dir, "dim_test"))
        
        # Create embeddings with wrong dimension
        wrong_embeddings = [np.random.rand(256).astype(np.float32) for _ in sample_chunks]
        
        # This should raise an error or handle gracefully
        with pytest.raises(Exception):
            store.add_documents(sample_chunks, wrong_embeddings)

class TestVectorStoreManager:
    """Test the vector store manager high-level interface."""
    
    def test_initialization(self):
        """Test manager initialization."""
        manager = VectorStoreManager(embedding_dimension=384)
        assert manager.store.dimension == 384
    
    def test_add_document_chunks(self, sample_chunks, sample_embeddings):
        """Test adding document chunks through manager."""
        manager = VectorStoreManager(embedding_dimension=384)
        
        # Add chunks
        manager.add_document_chunks(sample_chunks, sample_embeddings)
        
        # Verify addition
        stats = manager.get_stats()
        assert stats['total_chunks'] == len(sample_chunks)
        assert stats['unique_documents'] == 1
        assert 'test_doc' in stats['document_ids']
    
    def test_search_similar(self, sample_chunks, sample_embeddings):
        """Test searching for similar chunks through manager."""
        manager = VectorStoreManager(embedding_dimension=384)
        
        # Add chunks
        manager.add_document_chunks(sample_chunks, sample_embeddings)
        
        # Search
        query_embedding = np.random.rand(384).astype(np.float32)
        results = manager.search_similar(query_embedding, top_k=2)
        
        # Verify results
        assert len(results) == 2
        assert all(isinstance(result, SearchResult) for result in results)
    
    def test_remove_document(self, sample_chunks, sample_embeddings):
        """Test removing document through manager."""
        manager = VectorStoreManager(embedding_dimension=384)
        
        # Add chunks
        manager.add_document_chunks(sample_chunks, sample_embeddings)
        
        # Remove document
        deleted_count = manager.remove_document("test_doc")
        
        # Verify removal
        assert deleted_count > 0
        stats = manager.get_stats()
        assert stats['total_chunks'] == 0
        assert stats['unique_documents'] == 0
    
    def test_get_stats(self, sample_chunks, sample_embeddings):
        """Test getting vector store statistics."""
        manager = VectorStoreManager(embedding_dimension=384)
        
        # Initial stats
        stats = manager.get_stats()
        assert stats['total_chunks'] == 0
        assert stats['unique_documents'] == 0
        assert stats['document_ids'] == []
        
        # Add chunks and check stats
        manager.add_document_chunks(sample_chunks, sample_embeddings)
        stats = manager.get_stats()
        assert stats['total_chunks'] == len(sample_chunks)
        assert stats['unique_documents'] == 1
        assert 'test_doc' in stats['document_ids']

class TestSearchResult:
    """Test SearchResult functionality."""
    
    def test_search_result_creation(self):
        """Test creating SearchResult objects."""
        result = SearchResult(
            chunk_id="test_chunk_1",
            text="This is test text",
            score=0.85,
            metadata={"document_id": "test_doc"}
        )
        
        assert result.chunk_id == "test_chunk_1"
        assert result.text == "This is test text"
        assert result.score == 0.85
        assert result.metadata["document_id"] == "test_doc"