"""Document ingestion pipeline for SEC filings and research papers."""

import os
import hashlib
import json
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import fitz  # PyMuPDF
import requests
from io import BytesIO
from dataclasses import dataclass

from .config import config
from .chunking import chunk_document, TextChunk
from .embeddings import create_embedding_generator
from .vector_store import VectorStoreManager

@dataclass
class DocumentMetadata:
    """Metadata for an ingested document."""
    document_id: str
    filename: str
    file_size: int
    file_hash: str
    upload_timestamp: str
    document_type: str
    ticker: Optional[str] = None
    filing_date: Optional[str] = None
    fiscal_year: Optional[str] = None

class DocumentProcessor:
    """Handles document processing and ingestion."""
    
    def __init__(self):
        """Initialize document processor."""
        self.embedding_generator = create_embedding_generator()
        self.vector_store = VectorStoreManager()
    
    def process_pdf_file(self, file_path: str, metadata: Dict[str, Any] = None) -> Tuple[str, List[TextChunk]]:
        """
        Process a PDF file and extract text.
        
        Args:
            file_path: Path to PDF file
            metadata: Additional metadata for the document
            
        Returns:
            Tuple of (document_id, list_of_chunks)
        """
        if metadata is None:
            metadata = {}
        
        # Generate document ID from file hash
        document_id = self._generate_document_id(file_path)
        
        # Extract text from PDF
        text = self._extract_text_from_pdf(file_path)
        
        if not text.strip():
            raise ValueError("No text could be extracted from PDF")
        
        # Create document metadata
        file_stats = os.stat(file_path)
        doc_metadata = DocumentMetadata(
            document_id=document_id,
            filename=os.path.basename(file_path),
            file_size=file_stats.st_size,
            file_hash=self._calculate_file_hash(file_path),
            upload_timestamp=str(file_stats.st_mtime),
            document_type=metadata.get("document_type", "SEC_FILING"),
            ticker=metadata.get("ticker"),
            filing_date=metadata.get("filing_date"),
            fiscal_year=metadata.get("fiscal_year")
        )
        
        # Save extracted text
        self._save_extracted_text(document_id, text, doc_metadata)
        
        # Chunk the document
        chunks = chunk_document(
            text=text,
            document_id=document_id,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            metadata={
                **metadata,
                "filename": doc_metadata.filename,
                "document_type": doc_metadata.document_type,
                "ticker": doc_metadata.ticker
            }
        )
        
        print(f"Processed PDF '{doc_metadata.filename}' into {len(chunks)} chunks")
        return document_id, chunks
    
    def process_uploaded_file(self, uploaded_file, metadata: Dict[str, Any] = None) -> str:
        """
        Process an uploaded file (for Streamlit integration).
        
        Args:
            uploaded_file: Streamlit uploaded file object
            metadata: Additional metadata
            
        Returns:
            Document ID of processed document
        """
        if metadata is None:
            metadata = {}
        
        # Save uploaded file temporarily
        temp_path = os.path.join(config.uploads_dir, uploaded_file.name)
        
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        try:
            # Process the file
            document_id, chunks = self.process_pdf_file(temp_path, metadata)
            
            # Generate embeddings and store in vector database
            self._embed_and_store_chunks(chunks)
            
            return document_id
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    def ingest_document(self, file_path: str, metadata: Dict[str, Any] = None) -> str:
        """
        Complete ingestion pipeline for a document.
        
        Args:
            file_path: Path to document file
            metadata: Additional metadata
            
        Returns:
            Document ID of ingested document
        """
        # Check if document already exists
        document_id = self._generate_document_id(file_path)
        existing_docs = self.vector_store.get_stats()["document_ids"]
        
        if document_id in existing_docs:
            print(f"Document {document_id} already exists in vector store")
            return document_id
        
        # Process document
        document_id, chunks = self.process_pdf_file(file_path, metadata)
        
        # Generate embeddings and store
        self._embed_and_store_chunks(chunks)
        
        return document_id
    
    def remove_document(self, document_id: str) -> bool:
        """
        Remove a document from the system.
        
        Args:
            document_id: ID of document to remove
            
        Returns:
            True if document was removed, False if not found
        """
        # Remove from vector store
        deleted_count = self.vector_store.remove_document(document_id)
        
        # Remove processed text file
        text_file_path = os.path.join(config.processed_dir, f"{document_id}.json")
        if os.path.exists(text_file_path):
            os.remove(text_file_path)
        
        if deleted_count > 0:
            print(f"Removed document {document_id} ({deleted_count} chunks)")
            return True
        else:
            print(f"Document {document_id} not found")
            return False
    
    def _extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text content from PDF file."""
        try:
            doc = fitz.open(file_path)
            text_parts = []
            
            for page_num in range(doc.page_count):
                page = doc[page_num]
                text = page.get_text()
                
                # Clean up text
                text = self._clean_extracted_text(text)
                if text.strip():
                    text_parts.append(f"--- Page {page_num + 1} ---\n{text}")
            
            doc.close()
            
            if not text_parts:
                raise ValueError("No text content found in PDF")
            
            return "\n\n".join(text_parts)
        
        except Exception as e:
            raise RuntimeError(f"Failed to extract text from PDF: {str(e)}")
    
    def _clean_extracted_text(self, text: str) -> str:
        """Clean extracted text by removing excessive whitespace and artifacts."""
        import re
        
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        
        # Remove page headers/footers (common patterns)
        text = re.sub(r'\n.*?Page \d+.*?\n', '\n', text, flags=re.IGNORECASE)
        text = re.sub(r'\n.*?Table of Contents.*?\n', '\n', text, flags=re.IGNORECASE)
        
        return text.strip()
    
    def _generate_document_id(self, file_path: str) -> str:
        """Generate a unique document ID based on file content."""
        file_hash = self._calculate_file_hash(file_path)
        filename = os.path.basename(file_path)
        return f"{filename}_{file_hash[:8]}"
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate SHA-256 hash of file content."""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()
    
    def _save_extracted_text(self, document_id: str, text: str, metadata: DocumentMetadata) -> None:
        """Save extracted text and metadata to processed directory."""
        data = {
            "document_id": document_id,
            "text": text,
            "metadata": {
                "filename": metadata.filename,
                "file_size": metadata.file_size,
                "file_hash": metadata.file_hash,
                "upload_timestamp": metadata.upload_timestamp,
                "document_type": metadata.document_type,
                "ticker": metadata.ticker,
                "filing_date": metadata.filing_date,
                "fiscal_year": metadata.fiscal_year
            }
        }
        
        file_path = os.path.join(config.processed_dir, f"{document_id}.json")
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def _embed_and_store_chunks(self, chunks: List[TextChunk]) -> None:
        """Generate embeddings for chunks and store in vector database."""
        if not chunks:
            return
        
        print(f"Generating embeddings for {len(chunks)} chunks...")
        
        # Extract text from chunks
        texts = [chunk.text for chunk in chunks]
        
        # Generate embeddings in batches
        embedding_results = self.embedding_generator.generate_embeddings_batch(texts)
        embeddings = [result.embedding for result in embedding_results]
        
        # Store in vector database
        self.vector_store.add_document_chunks(chunks, embeddings)
        
        print(f"Successfully stored {len(chunks)} chunks in vector database")

class SECFilingIngester:
    """Specialized ingester for SEC filings with metadata extraction."""
    
    def __init__(self):
        """Initialize SEC filing ingester."""
        self.processor = DocumentProcessor()
    
    def ingest_10k_filing(self, file_path: str, ticker: str, fiscal_year: str = None, 
                         filing_date: str = None) -> str:
        """
        Ingest a 10-K SEC filing with appropriate metadata.
        
        Args:
            file_path: Path to 10-K PDF file
            ticker: Stock ticker symbol
            fiscal_year: Fiscal year of the filing
            filing_date: Date of filing
            
        Returns:
            Document ID
        """
        metadata = {
            "document_type": "10-K",
            "ticker": ticker.upper(),
            "fiscal_year": fiscal_year,
            "filing_date": filing_date
        }
        
        return self.processor.ingest_document(file_path, metadata)
    
    def extract_ticker_from_filename(self, filename: str) -> Optional[str]:
        """
        Attempt to extract ticker symbol from filename.
        
        Args:
            filename: Name of the file
            
        Returns:
            Ticker symbol if found, None otherwise
        """
        import re
        
        # Common patterns for ticker symbols in filenames
        patterns = [
            r'([A-Z]{1,5})[-_]10[kK]',  # AAPL-10K or AAPL_10k
            r'10[kK][-_]([A-Z]{1,5})',  # 10K-AAPL or 10k_AAPL
            r'^([A-Z]{1,5})[-_]',       # AAPL- or AAPL_
            r'[-_]([A-Z]{1,5})[-_]',    # -AAPL- or _AAPL_
        ]
        
        for pattern in patterns:
            match = re.search(pattern, filename.upper())
            if match:
                return match.group(1)
        
        return None

def create_ingester() -> DocumentProcessor:
    """Factory function to create document processor."""
    return DocumentProcessor()

def create_sec_ingester() -> SECFilingIngester:
    """Factory function to create SEC filing ingester."""
    return SECFilingIngester()