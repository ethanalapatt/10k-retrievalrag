"""Text chunking utilities for document processing."""

from typing import List, Dict, Any
import re
import tiktoken
from dataclasses import dataclass

@dataclass
class TextChunk:
    """Represents a chunk of text with metadata."""
    text: str
    start_char: int
    end_char: int
    chunk_id: str
    metadata: Dict[str, Any]

class TextChunker:
    """Handles text chunking with overlap and token counting."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, model_name: str = "gpt-4"):
        """
        Initialize the text chunker.
        
        Args:
            chunk_size: Target size of each chunk in tokens
            chunk_overlap: Number of overlapping tokens between chunks
            model_name: Model name for token encoding
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        try:
            self.encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            # Fallback to a common encoding if model not found
            self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text using the model's tokenizer."""
        return len(self.encoding.encode(text))
    
    def split_by_sentences(self, text: str) -> List[str]:
        """Split text into sentences while preserving structure."""
        # Use regex to split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def chunk_text(self, text: str, document_id: str, metadata: Dict[str, Any] = None) -> List[TextChunk]:
        """
        Chunk text into overlapping segments.
        
        Args:
            text: Text to chunk
            document_id: Unique identifier for the source document
            metadata: Additional metadata to include with each chunk
            
        Returns:
            List of TextChunk objects
        """
        if metadata is None:
            metadata = {}
        
        # Add document ID to metadata
        metadata = {**metadata, "document_id": document_id}
        
        # Split into sentences first
        sentences = self.split_by_sentences(text)
        
        chunks = []
        current_chunk = ""
        current_start = 0
        chunk_index = 0
        
        for i, sentence in enumerate(sentences):
            # Calculate potential new chunk
            potential_chunk = current_chunk + (" " if current_chunk else "") + sentence
            
            # Check if adding this sentence would exceed chunk size
            if self.count_tokens(potential_chunk) > self.chunk_size and current_chunk:
                # Create chunk from current content
                chunk_end = current_start + len(current_chunk)
                chunk = TextChunk(
                    text=current_chunk.strip(),
                    start_char=current_start,
                    end_char=chunk_end,
                    chunk_id=f"{document_id}_chunk_{chunk_index}",
                    metadata={**metadata, "chunk_index": chunk_index}
                )
                chunks.append(chunk)
                
                # Handle overlap: find overlap point
                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = overlap_text + (" " if overlap_text else "") + sentence
                current_start = chunk_end - len(overlap_text)
                chunk_index += 1
            else:
                # Add sentence to current chunk
                current_chunk = potential_chunk
        
        # Add the final chunk if there's remaining content
        if current_chunk.strip():
            chunk_end = current_start + len(current_chunk)
            chunk = TextChunk(
                text=current_chunk.strip(),
                start_char=current_start,
                end_char=chunk_end,
                chunk_id=f"{document_id}_chunk_{chunk_index}",
                metadata={**metadata, "chunk_index": chunk_index}
            )
            chunks.append(chunk)
        
        return chunks
    
    def _get_overlap_text(self, text: str) -> str:
        """Get overlap text from the end of a chunk."""
        # Split into sentences and take the last few that fit in overlap size
        sentences = self.split_by_sentences(text)
        overlap_text = ""
        
        # Work backwards through sentences
        for sentence in reversed(sentences):
            potential_overlap = sentence + (" " + overlap_text if overlap_text else "")
            if self.count_tokens(potential_overlap) <= self.chunk_overlap:
                overlap_text = potential_overlap
            else:
                break
        
        return overlap_text

def chunk_document(text: str, document_id: str, chunk_size: int = 1000, 
                  chunk_overlap: int = 200, metadata: Dict[str, Any] = None) -> List[TextChunk]:
    """
    Convenience function to chunk a document.
    
    Args:
        text: Document text to chunk
        document_id: Unique identifier for the document
        chunk_size: Target chunk size in tokens
        chunk_overlap: Overlap between chunks in tokens
        metadata: Additional metadata for chunks
        
    Returns:
        List of TextChunk objects
    """
    chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return chunker.chunk_text(text, document_id, metadata)