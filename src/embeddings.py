"""Embedding generation utilities using OpenAI and HuggingFace models."""

from typing import List, Union
import numpy as np
from openai import OpenAI
import asyncio
from dataclasses import dataclass
from .config import config

@dataclass
class EmbeddingResult:
    """Result of embedding generation."""
    embedding: np.ndarray
    model: str
    token_count: int

class EmbeddingGenerator:
    """Handles embedding generation with support for multiple providers."""
    
    def __init__(self, model_name: str = None, api_key: str = None):
        """
        Initialize embedding generator.
        
        Args:
            model_name: Name of the embedding model to use
            api_key: API key for the service (OpenAI)
        """
        self.model_name = model_name or config.embedding_model
        self.api_key = api_key or config.openai_api_key
        
        # Initialize OpenAI client
        if self.model_name.startswith("text-embedding"):
            self.client = OpenAI(api_key=self.api_key)
            self.provider = "openai"
        else:
            raise ValueError(f"Unsupported embedding model: {self.model_name}")
    
    def generate_embedding(self, text: str) -> EmbeddingResult:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            EmbeddingResult with embedding vector and metadata
        """
        if self.provider == "openai":
            return self._generate_openai_embedding(text)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 100) -> List[EmbeddingResult]:
        """
        Generate embeddings for multiple texts in batches.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process in each batch
            
        Returns:
            List of EmbeddingResult objects
        """
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_results = self._generate_openai_embeddings_batch(batch)
            results.extend(batch_results)
        
        return results
    
    def _generate_openai_embedding(self, text: str) -> EmbeddingResult:
        """Generate embedding using OpenAI API."""
        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=text,
                encoding_format="float"
            )
            
            embedding = np.array(response.data[0].embedding, dtype=np.float32)
            token_count = response.usage.total_tokens
            
            return EmbeddingResult(
                embedding=embedding,
                model=self.model_name,
                token_count=token_count
            )
        except Exception as e:
            raise RuntimeError(f"Failed to generate OpenAI embedding: {str(e)}")
    
    def _generate_openai_embeddings_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        """Generate embeddings for a batch of texts using OpenAI API."""
        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=texts,
                encoding_format="float"
            )
            
            results = []
            for i, data in enumerate(response.data):
                embedding = np.array(data.embedding, dtype=np.float32)
                results.append(EmbeddingResult(
                    embedding=embedding,
                    model=self.model_name,
                    token_count=response.usage.total_tokens // len(texts)  # Approximate per-text tokens
                ))
            
            return results
        except Exception as e:
            raise RuntimeError(f"Failed to generate OpenAI embeddings batch: {str(e)}")

class HuggingFaceEmbeddingGenerator(EmbeddingGenerator):
    """Embedding generator using HuggingFace transformers (for local models)."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize HuggingFace embedding generator.
        
        Args:
            model_name: HuggingFace model name
        """
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.model_name = model_name
            self.provider = "huggingface"
        except ImportError:
            raise ImportError("sentence-transformers package is required for HuggingFace embeddings")
    
    def generate_embedding(self, text: str) -> EmbeddingResult:
        """Generate embedding using HuggingFace model."""
        try:
            embedding = self.model.encode([text])[0]
            return EmbeddingResult(
                embedding=np.array(embedding, dtype=np.float32),
                model=self.model_name,
                token_count=len(text.split())  # Approximate token count
            )
        except Exception as e:
            raise RuntimeError(f"Failed to generate HuggingFace embedding: {str(e)}")
    
    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> List[EmbeddingResult]:
        """Generate embeddings for multiple texts using HuggingFace model."""
        try:
            embeddings = self.model.encode(texts, batch_size=batch_size)
            results = []
            
            for i, embedding in enumerate(embeddings):
                results.append(EmbeddingResult(
                    embedding=np.array(embedding, dtype=np.float32),
                    model=self.model_name,
                    token_count=len(texts[i].split())  # Approximate token count
                ))
            
            return results
        except Exception as e:
            raise RuntimeError(f"Failed to generate HuggingFace embeddings batch: {str(e)}")

def create_embedding_generator(model_name: str = None) -> Union[EmbeddingGenerator, HuggingFaceEmbeddingGenerator]:
    """
    Factory function to create appropriate embedding generator.
    
    Args:
        model_name: Model name to use for embeddings
        
    Returns:
        Appropriate embedding generator instance
    """
    model_name = model_name or config.embedding_model
    
    if model_name.startswith("text-embedding"):
        return EmbeddingGenerator(model_name)
    elif model_name.startswith("sentence-transformers/"):
        return HuggingFaceEmbeddingGenerator(model_name)
    else:
        # Default to OpenAI for unknown models
        return EmbeddingGenerator(model_name)