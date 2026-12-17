"""Split document text into overlapping, token-bounded chunks."""

import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import tiktoken

SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n\s*\n")


@dataclass
class TextChunk:
    text: str
    start_char: int
    end_char: int
    chunk_id: str
    metadata: Dict[str, Any]


class TextChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, model_name: str = "gpt-4"):
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Chunk overlap must be nonnegative and smaller than chunk size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        try:
            self.encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            self.encoding = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Treat document text, including tokenizer markers, as ordinary input."""
        return len(self.encoding.encode_ordinary(text))

    def split_by_sentences(self, text: str) -> List[str]:
        return [part.strip() for part in SENTENCE_BREAK.split(text) if part.strip()]

    def chunk_text(
        self, text: str, document_id: str, metadata: Optional[Dict[str, Any]] = None
    ) -> List[TextChunk]:
        chunks = []
        start = len(text) - len(text.lstrip())
        stop = len(text.rstrip())
        sentence_ends = [
            match.start() for match in SENTENCE_BREAK.finditer(text) if match.start() < stop
        ]
        sentence_ends.append(stop)
        previous_end = start

        while start < stop:
            end = start
            # Ignore sentence ends inside the previous chunk's overlap.
            first_boundary = bisect_right(sentence_ends, previous_end)
            for index in range(first_boundary, len(sentence_ends)):
                boundary = sentence_ends[index]
                if self.count_tokens(text[start:boundary].strip()) > self.chunk_size:
                    if end == start:
                        end = self._prefix_end(text, start, boundary, self.chunk_size)
                    break
                end = boundary

            if end <= previous_end and start < previous_end:
                start = previous_end
                continue
            if end <= start:
                raise ValueError("Chunk size is too small to encode the PDF text.")

            content = text[start:end].strip()
            if content:
                offset = text.find(content, start, end)
                index = len(chunks)
                chunks.append(
                    TextChunk(
                        text=content,
                        start_char=offset,
                        end_char=offset + len(content),
                        chunk_id=f"{document_id}_chunk_{index}",
                        metadata={
                            **(metadata or {}),
                            "document_id": document_id,
                            "chunk_index": index,
                        },
                    )
                )

            if end == stop:
                break
            previous_end = end
            # Find a suffix within the overlap budget and guarantee progress.
            first, last = start + 1, end
            while first < last:
                middle = (first + last) // 2
                if self.count_tokens(text[middle:end]) <= self.chunk_overlap:
                    last = middle
                else:
                    first = middle + 1
            start = first if self.chunk_overlap else end

        return chunks

    def _prefix_end(self, text: str, start: int, end: int, token_limit: int) -> int:
        """Find a character boundary within budget even for an unbroken passage."""
        first, last = start, end
        while first < last:
            middle = (first + last + 1) // 2
            if self.count_tokens(text[start:middle].strip()) <= token_limit:
                first = middle
            else:
                last = middle - 1
        return first


def chunk_document(
    text: str,
    document_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    metadata: Optional[Dict[str, Any]] = None,
) -> List[TextChunk]:
    return TextChunker(chunk_size, chunk_overlap).chunk_text(text, document_id, metadata)
