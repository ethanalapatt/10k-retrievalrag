"""Vector database operations using FAISS for efficient similarity search."""

import os
import pickle
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import faiss
from dataclasses import dataclass, asdict
from .config import config
from .chunking import TextChunk

@dataclass
class VectorDocument:
    """Document stored in vector database."""
    chunk_id: str
    text: str
    embedding: np.ndarray
    metadata: Dict[str, Any]

@dataclass
class SearchResult:
    """Result from vector similarity search."""
    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any]

class FAISSVectorStore:
    """FAISS-based vector store for similarity search."""
    
    def __init__(self, dimension: int = 1536, index_path: str = None):
        """
        Initialize FAISS vector store.
        
        Args:
            dimension: Dimension of embedding vectors
            index_path: Path to save/load FAISS index
        """
        self.dimension = dimension
        self.index_path = index_path or os.path.join(config.vector_db_path, "faiss_index")
        self.metadata_path = self.index_path + "_metadata.pkl"
        
        # Initialize FAISS index (using IndexFlatIP for cosine similarity)
        self.index = faiss.IndexFlatIP(dimension)
        
        # Store metadata separately (FAISS only stores vectors)
        self.documents: List[VectorDocument] = []
        self.chunk_id_to_index: Dict[str, int] = {}
        
        # Load existing index if available
        self._load_index()
    
    def add_documents(self, chunks: List[TextChunk], embeddings: List[np.ndarray]) -> None:
        """
        Add documents with embeddings to the vector store.
        
        Args:
            chunks: List of text chunks
            embeddings: Corresponding embedding vectors
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        
        # Normalize embeddings for cosine similarity
        embeddings_array = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings_array)
        
        # Add to FAISS index
        self.index.add(embeddings_array)
        
        # Store metadata
        start_idx = len(self.documents)
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            doc = VectorDocument(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                embedding=embedding,
                metadata=chunk.metadata
            )
            self.documents.append(doc)
            self.chunk_id_to_index[chunk.chunk_id] = start_idx + i
        
        print(f"Added {len(chunks)} documents to vector store. Total: {len(self.documents)}")
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[SearchResult]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            
        Returns:
            List of SearchResult objects sorted by similarity score
        """
        if len(self.documents) == 0:
            return []
        
        # Normalize query embedding
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query_embedding)
        
        # Search FAISS index
        scores, indices = self.index.search(query_embedding, min(top_k, len(self.documents)))
        
        # Convert results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  # Valid result
                doc = self.documents[idx]
                results.append(SearchResult(
                    chunk_id=doc.chunk_id,
                    text=doc.text,
                    score=float(score),
                    metadata=doc.metadata
                ))
        
        return results
    
    def delete_document(self, document_id: str) -> int:
        """
        Delete all chunks belonging to a document.
        
        Args:
            document_id: ID of document to delete
            
        Returns:
            Number of chunks deleted
        """
        # Find indices of chunks to delete
        indices_to_delete = []
        for i, doc in enumerate(self.documents):
            if doc.metadata.get("document_id") == document_id:
                indices_to_delete.append(i)
        
        if not indices_to_delete:
            return 0
        
        # FAISS doesn't support efficient deletion, so we rebuild the index
        # This is acceptable for an MVP but would need optimization for production
        remaining_docs = [doc for i, doc in enumerate(self.documents) if i not in indices_to_delete]
        remaining_embeddings = [doc.embedding for doc in remaining_docs]
        
        # Rebuild index
        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents = []
        self.chunk_id_to_index = {}
        
        if remaining_docs:
            # Re-add remaining documents
            embeddings_array = np.array(remaining_embeddings, dtype=np.float32)
            faiss.normalize_L2(embeddings_array)
            self.index.add(embeddings_array)
            
            for i, doc in enumerate(remaining_docs):
                self.documents.append(doc)
                self.chunk_id_to_index[doc.chunk_id] = i
        
        deleted_count = len(indices_to_delete)
        print(f"Deleted {deleted_count} chunks for document '{document_id}'")
        return deleted_count
    
    def get_document_count(self) -> int:
        """Get total number of documents in the store."""
        return len(self.documents)
    
    def get_document_ids(self) -> List[str]:
        """Get list of unique document IDs."""
        doc_ids = set()
        for doc in self.documents:
            doc_id = doc.metadata.get("document_id")
            if doc_id:
                doc_ids.add(doc_id)
        return list(doc_ids)
    
    def save_index(self) -> None:
        """Save FAISS index and metadata to disk."""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, self.index_path)
        
        # Save metadata
        metadata = {
            "documents": [asdict(doc) for doc in self.documents],
            "chunk_id_to_index": self.chunk_id_to_index,
            "dimension": self.dimension
        }
        
        with open(self.metadata_path, "wb") as f:
            pickle.dump(metadata, f)
        
        print(f"Saved vector store with {len(self.documents)} documents")
    
    def _load_index(self) -> None:
        """Load FAISS index and metadata from disk."""
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            try:
                # Load FAISS index
                self.index = faiss.read_index(self.index_path)
                
                # Load metadata
                with open(self.metadata_path, "rb") as f:
                    metadata = pickle.load(f)
                
                # Reconstruct documents
                self.documents = []
                for doc_dict in metadata["documents"]:
                    # Convert embedding back to numpy array
                    doc_dict["embedding"] = np.array(doc_dict["embedding"])
                    self.documents.append(VectorDocument(**doc_dict))
                
                self.chunk_id_to_index = metadata["chunk_id_to_index"]
                self.dimension = metadata["dimension"]
                
                print(f"Loaded vector store with {len(self.documents)} documents")
            except Exception as e:
                print(f"Failed to load existing index: {e}")
                # Initialize empty index
                self.index = faiss.IndexFlatIP(self.dimension)
                self.documents = []
                self.chunk_id_to_index = {}

class VectorStoreManager:
    """High-level interface for vector store operations."""
    
    def __init__(self, embedding_dimension: int = 1536):
        """
        Initialize vector store manager.
        
        Args:
            embedding_dimension: Dimension of embedding vectors
        """
        self.store = FAISSVectorStore(dimension=embedding_dimension)
    
    def add_document_chunks(self, chunks: List[TextChunk], embeddings: List[np.ndarray]) -> None:
        """Add document chunks with embeddings to the store."""
        self.store.add_documents(chunks, embeddings)
        self.store.save_index()
    
    def search_similar(self, query_embedding: np.ndarray, top_k: int = None) -> List[SearchResult]:
        """Search for similar chunks."""
        top_k = top_k or config.top_k
        return self.store.search(query_embedding, top_k)
    
    def remove_document(self, document_id: str) -> int:
        """Remove all chunks for a document."""
        deleted_count = self.store.delete_document(document_id)
        if deleted_count > 0:
            self.store.save_index()
        return deleted_count
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        return {
            "total_chunks": self.store.get_document_count(),
            "unique_documents": len(self.store.get_document_ids()),
            "document_ids": self.store.get_document_ids()
        }