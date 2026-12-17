"""Vector database operations using FAISS for efficient similarity search."""

import json
import logging
import os
import pickle
import tempfile
from pathlib import Path
from threading import RLock
import numpy as np
from typing import List, Dict, Any, Optional
import faiss
from dataclasses import dataclass
from .config import config
from .chunking import TextChunk

STORE_LOCK = RLock()
logger = logging.getLogger(__name__)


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
        self.index_path = os.fspath(index_path or Path(config.vector_db_path) / "faiss_index")
        self.metadata_path = self.index_path + "_metadata.pkl"
        self.snapshot_path = Path(self.index_path + ".npz")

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

        if not chunks:
            return
        if np.shape(embeddings) != (len(chunks), self.dimension):
            raise ValueError(
                f"Expected {self.dimension}-dimensional embeddings. Check EMBEDDING_MODEL and VECTOR_DB_PATH."
            )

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
                metadata=chunk.metadata,
            )
            self.documents.append(doc)
            self.chunk_id_to_index[chunk.chunk_id] = start_idx + i

        print(f"Added {len(chunks)} documents to vector store. Total: {len(self.documents)}")

    def search(
        self, query_embedding: np.ndarray, top_k: int = 5, document_filter: Optional[str] = None
    ) -> List[SearchResult]:
        """
        Search for similar documents.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return

        Returns:
            List of SearchResult objects sorted by similarity score
        """
        if not self.documents:
            return []

        query = query_embedding.reshape(1, -1).astype(np.float32)
        if query.shape[1] != self.dimension:
            raise ValueError(
                "The query embedding does not match the index. Check EMBEDDING_MODEL and VECTOR_DB_PATH."
            )
        faiss.normalize_L2(query)

        if document_filter is None:
            scores, indices = self.index.search(query, min(top_k, len(self.documents)))
            matches = [
                (self.documents[index], score) for score, index in zip(scores[0], indices[0])
            ]
        else:
            candidate_indices = [
                index
                for index, document in enumerate(self.documents)
                if document.metadata.get("document_id") == document_filter
            ]
            if not candidate_indices:
                return []
            vectors = self.index.reconstruct_batch(np.asarray(candidate_indices, dtype=np.int64))
            scores = vectors @ query[0]
            ranked = np.argsort(-scores, kind="stable")[:top_k]
            matches = [
                (self.documents[candidate_indices[index]], scores[index]) for index in ranked
            ]

        return [
            SearchResult(document.chunk_id, document.text, float(score), document.metadata)
            for document, score in matches
        ]

    def delete_document(self, document_id: str) -> int:
        """
        Delete all chunks belonging to a document.

        Args:
            document_id: ID of document to delete

        Returns:
            Number of chunks deleted
        """
        remaining = [
            document
            for document in self.documents
            if document.metadata.get("document_id") != document_id
        ]
        deleted_count = len(self.documents) - len(remaining)
        if deleted_count:
            self._replace_documents(remaining)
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
        return sorted(doc_ids)

    def save_index(self) -> None:
        """Atomically persist embeddings and metadata in a single snapshot."""
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        records = [
            {"chunk_id": doc.chunk_id, "text": doc.text, "metadata": doc.metadata}
            for doc in self.documents
        ]
        embeddings = np.asarray(
            [doc.embedding for doc in self.documents], dtype=np.float32
        ).reshape(-1, self.dimension)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.snapshot_path.parent, delete=False) as file:
                temporary_path = Path(file.name)
                np.savez_compressed(file, embeddings=embeddings, records=json.dumps(records))
                file.flush()
                os.fsync(file.fileno())
            temporary_path.replace(self.snapshot_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        for legacy_path in (self.index_path, self.metadata_path):
            try:
                Path(legacy_path).unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove superseded index file %s", legacy_path)

    def _load_index(self) -> None:
        """Read the current snapshot or the repository's legacy metadata format."""
        if self.snapshot_path.exists():
            with np.load(self.snapshot_path, allow_pickle=False) as snapshot:
                records = json.loads(snapshot["records"].item())
                embeddings = snapshot["embeddings"]
            if embeddings.ndim != 2 or len(embeddings) != len(records):
                raise ValueError("The saved vector store is inconsistent.")
            self.dimension = embeddings.shape[1]
            documents = [
                VectorDocument(**record, embedding=embedding)
                for record, embedding in zip(records, embeddings)
            ]
        elif os.path.exists(self.metadata_path):
            # Read only an existing, trusted local store created by earlier versions.
            with open(self.metadata_path, "rb") as file:
                metadata = pickle.load(file)
            self.dimension = metadata["dimension"]
            documents = [VectorDocument(**document) for document in metadata["documents"]]
        else:
            return

        self._replace_documents(documents)

    def _replace_documents(self, documents: List[VectorDocument]) -> None:
        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents = documents
        self.chunk_id_to_index = {doc.chunk_id: i for i, doc in enumerate(documents)}
        if documents:
            vectors = np.asarray([doc.embedding for doc in documents], dtype=np.float32)
            faiss.normalize_L2(vectors)
            self.index.add(vectors)


class VectorStoreManager:
    """Work with the latest saved index for each operation in this process."""

    def __init__(self, embedding_dimension: Optional[int] = None):
        self.embedding_dimension = embedding_dimension or (
            3072 if config.embedding_model == "text-embedding-3-large" else 1536
        )
        self.store = self._open_store()

    def _open_store(self) -> FAISSVectorStore:
        return FAISSVectorStore(dimension=self.embedding_dimension)

    def add_document_chunks(self, chunks: List[TextChunk], embeddings: List[np.ndarray]) -> None:
        with STORE_LOCK:
            store = self._open_store()
            store.add_documents(chunks, embeddings)
            store.save_index()
            self.store = store

    def search_similar(
        self,
        query_embedding: np.ndarray,
        top_k: Optional[int] = None,
        document_filter: Optional[str] = None,
    ) -> List[SearchResult]:
        self.store = self._open_store()
        return self.store.search(query_embedding, top_k or config.top_k, document_filter)

    def remove_document(self, document_id: str) -> int:
        with STORE_LOCK:
            store = self._open_store()
            deleted_count = store.delete_document(document_id)
            if deleted_count:
                store.save_index()
            self.store = store
            return deleted_count

    def get_stats(self) -> Dict[str, Any]:
        self.store = self._open_store()
        documents = {}
        for chunk in self.store.documents:
            document_id = chunk.metadata.get("document_id")
            if document_id and document_id not in documents:
                documents[document_id] = chunk.metadata
        return {
            "total_chunks": self.store.get_document_count(),
            "unique_documents": len(documents),
            "document_ids": sorted(documents),
            "documents": documents,
        }
