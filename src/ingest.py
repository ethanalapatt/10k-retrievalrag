"""Extract, index, and manage PDFs."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

from .chunking import TextChunk, TextChunker
from .config import config
from .embeddings import create_embedding_generator
from .vector_store import STORE_LOCK, VectorStoreManager


@dataclass
class DocumentMetadata:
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
    def __init__(self):
        self.vector_store = VectorStoreManager()

    def process_pdf_file(
        self, file_path: str, metadata: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, List[TextChunk]]:
        """Extract a PDF and save its text and metadata without indexing it."""
        document_id, chunks, text, details = self._prepare_pdf(Path(file_path), metadata or {})
        self._save_extracted_text(document_id, text, details)
        return document_id, chunks

    def process_uploaded_file(
        self, uploaded_file, metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Stage an upload separately from other uploads and reuse standard ingestion."""
        filename = Path(uploaded_file.name.replace("\\", "/")).name
        if not filename.lower().endswith(".pdf"):
            raise ValueError("Choose a PDF file.")
        Path(config.uploads_dir).mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=config.uploads_dir) as directory:
            path = Path(directory) / filename
            # Keep enough room in the local filename for the document ID suffix.
            if len(filename.encode("utf-8")) > 230:
                raise ValueError("Shorten the PDF filename before uploading it.")
            path.write_bytes(uploaded_file.getbuffer())
            return self.ingest_document(str(path), metadata)

    def ingest_document(self, file_path: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        path = Path(file_path)
        file_hash = self._calculate_file_hash(path)
        document_id = f"{path.name}_{file_hash[:8]}"
        documents = self.vector_store.get_stats()["documents"]
        existing_id = self._existing_id(documents, document_id, file_hash)
        if existing_id:
            return existing_id

        document_id, chunks, text, details = self._prepare_pdf(path, metadata or {}, file_hash)
        generator = create_embedding_generator()
        embeddings = [
            item.embedding
            for item in generator.generate_embeddings_batch([chunk.text for chunk in chunks])
        ]
        with STORE_LOCK:
            documents = self.vector_store.get_stats()["documents"]
            existing_id = self._existing_id(documents, document_id, file_hash)
            if existing_id:
                return existing_id

            path = self._save_extracted_text(document_id, text, details)
            try:
                self.vector_store.add_document_chunks(chunks, embeddings)
            except Exception:
                path.unlink(missing_ok=True)
                raise
        return document_id

    @staticmethod
    def _existing_id(documents: dict, document_id: str, file_hash: str) -> Optional[str]:
        if document_id in documents:
            return document_id
        return next(
            (
                identifier
                for identifier, metadata in documents.items()
                if metadata.get("file_hash") == file_hash
            ),
            None,
        )

    def remove_document(self, document_id: str) -> bool:
        with STORE_LOCK:
            if not self.vector_store.remove_document(document_id):
                return False
            (Path(config.processed_dir) / f"{document_id}.json").unlink(missing_ok=True)
        return True

    def _prepare_pdf(self, path: Path, metadata: dict, file_hash: Optional[str] = None):
        file_hash = file_hash or self._calculate_file_hash(path)
        document_id = f"{path.name}_{file_hash[:8]}"
        details = DocumentMetadata(
            document_id=document_id,
            filename=path.name,
            file_size=path.stat().st_size,
            file_hash=file_hash,
            upload_timestamp=datetime.now(timezone.utc).isoformat(),
            document_type=metadata.get("document_type", "SEC_FILING"),
            ticker=metadata.get("ticker"),
            filing_date=metadata.get("filing_date"),
            fiscal_year=metadata.get("fiscal_year"),
        )
        chunker = TextChunker(config.chunk_size, config.chunk_overlap, config.embedding_model)
        chunk_metadata = {**metadata, **asdict(details)}
        chunks = []
        pages = []

        with pymupdf.open(path) as pdf:
            if not pdf.is_pdf:
                raise ValueError("Choose a valid PDF file.")
            if pdf.needs_pass:
                raise ValueError("Upload an unlocked copy of this password-protected PDF.")
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text(sort=True).strip()
                if not text:
                    continue
                pages.append(f"--- Page {page_number} ---\n{text}")
                for chunk in chunker.chunk_text(
                    text, document_id, {**chunk_metadata, "page": page_number}
                ):
                    index = len(chunks)
                    chunk.chunk_id = f"{document_id}_chunk_{index}"
                    chunk.metadata["chunk_index"] = index
                    chunks.append(chunk)

        if not chunks:
            raise ValueError("This PDF has no selectable text. Run OCR on the PDF and try again.")
        return document_id, chunks, "\n\n".join(pages), details

    @staticmethod
    def _calculate_file_hash(file_path: Path) -> str:
        digest = hashlib.sha256()
        with file_path.open("rb") as file:
            for block in iter(lambda: file.read(65536), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _save_extracted_text(document_id: str, text: str, metadata: DocumentMetadata) -> Path:
        directory = Path(config.processed_dir)
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"{document_id}.json"
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=directory, delete=False
            ) as file:
                temporary_path = Path(file.name)
                json.dump(
                    {"document_id": document_id, "text": text, "metadata": asdict(metadata)},
                    file,
                    ensure_ascii=False,
                )
            temporary_path.replace(destination)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return destination


class SECFilingIngester:
    """Specialized ingester for SEC filings with metadata extraction."""

    def __init__(self):
        """Initialize SEC filing ingester."""
        self.processor = DocumentProcessor()

    def ingest_10k_filing(
        self, file_path: str, ticker: str, fiscal_year: str = None, filing_date: str = None
    ) -> str:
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
            "filing_date": filing_date,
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
            r"([A-Z]{1,5})[-_]10[kK]",  # AAPL-10K or AAPL_10k
            r"10[kK][-_]([A-Z]{1,5})",  # 10K-AAPL or 10k_AAPL
            r"^([A-Z]{1,5})[-_]",  # AAPL- or AAPL_
            r"[-_]([A-Z]{1,5})[-_]",  # -AAPL- or _AAPL_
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
