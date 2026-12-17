"""Regression coverage for document scoping, PDF citations, and first-run setup."""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app import sample_pdf
from src import ingest, query
from src.chunking import TextChunker
from src.config import config
from src.vector_store import VectorStoreManager


class FakeEmbeddings:
    def generate_embedding(self, text):
        vector = np.zeros(1536, dtype=np.float32)
        if "supplier" in text.lower():
            vector[0] = 1
        elif "competing" in text.lower():
            vector[:2] = [1, 0.1]
        else:
            vector[1] = 1
        return SimpleNamespace(embedding=vector)

    def generate_embeddings_batch(self, passages):
        return [self.generate_embedding(passage) for passage in passages]


def test_upload_scoped_query_and_remove_use_the_latest_index(monkeypatch):
    monkeypatch.setattr(config, "openai_api_key", "test-key")
    monkeypatch.setattr(ingest, "create_embedding_generator", FakeEmbeddings)
    monkeypatch.setattr(query, "create_embedding_generator", FakeEmbeddings)
    requests = []

    def completion(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="The filing cites a supplier risk [1].")
                )
            ],
            usage=None,
        )

    monkeypatch.setattr(
        query,
        "OpenAI",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=completion))
        ),
    )
    manager = query.create_query_manager()
    processor = ingest.create_ingester()

    first_pdf = BytesIO(sample_pdf())
    first_pdf.name = "example-10k.pdf"
    first_id = processor.process_uploaded_file(first_pdf, {"fiscal_year": "2025"})
    first_pdf.name = "same-file-renamed.pdf"
    assert processor.process_uploaded_file(first_pdf) == first_id

    with pymupdf.open() as competing_pdf:
        competing_pdf.new_page().insert_text((40, 40), "Competing filing. Different source.")
        second = BytesIO(competing_pdf.tobytes())
    second.name = "competing.pdf"
    second_id = processor.process_uploaded_file(second)
    assert VectorStoreManager().get_stats()["total_chunks"] == 3

    result = manager.engine.query("What supplier risk is disclosed?", second_id, top_k=1)
    assert [source["metadata"]["document_id"] for source in result.sources] == [second_id]

    result = manager.chat("What supplier risk is disclosed?", "first-file", first_id)
    source = result["sources"][0]
    assert source["metadata"]["page"] == 2
    assert source["metadata"]["fiscal_year"] == "2025"
    assert "one supplier" in source["text"]
    assert "PDF page 2" in requests[-1]["messages"][-1]["content"]
    assert "competing.pdf" not in requests[-1]["messages"][-1]["content"]

    assert processor.remove_document(first_id)
    assert manager.chat("What supplier risk is disclosed?", "first-file", first_id)["sources"] == []
    assert not list(Path(config.uploads_dir).iterdir())
    assert not (Path(config.processed_dir) / f"{first_id}.json").exists()


def test_long_passage_stays_within_token_budget_without_losing_text():
    chunker = TextChunker(chunk_size=24, chunk_overlap=5)
    text = "year-over-year 売上 increased across segments " * 60
    chunks = chunker.chunk_text(text, "long-passage")

    assert len(chunks) > 1
    assert all(chunker.count_tokens(chunk.text) <= 24 for chunk in chunks)
    assert all(text[chunk.start_char : chunk.end_char] == chunk.text for chunk in chunks)
    covered = {index for chunk in chunks for index in range(chunk.start_char, chunk.end_char)}
    assert all(index in covered or char.isspace() for index, char in enumerate(text))


def test_app_loads_and_navigates_without_an_api_key(monkeypatch):
    monkeypatch.setattr(config, "openai_api_key", "")
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()

    assert not app.exception
    assert any("OPENAI_API_KEY" in element.value for element in app.info)
    next(button for button in app.button if button.label == "Open documents").click().run()
    assert not app.exception
    assert next(button for button in app.button if button.label == "Index document").disabled


def test_failed_embedding_can_be_retried_without_an_orphan(monkeypatch):
    def unavailable():
        raise RuntimeError("Embedding service unavailable")

    monkeypatch.setattr(ingest, "create_embedding_generator", unavailable)
    file = BytesIO(sample_pdf())
    file.name = "retry.pdf"
    processor = ingest.create_ingester()

    with pytest.raises(RuntimeError, match="unavailable"):
        processor.process_uploaded_file(file)
    assert processor.vector_store.get_stats()["unique_documents"] == 0
    assert not list(Path(config.processed_dir).glob("*.json"))
    assert not list(Path(config.uploads_dir).iterdir())

    monkeypatch.setattr(ingest, "create_embedding_generator", FakeEmbeddings)
    assert processor.process_uploaded_file(file)
    assert processor.vector_store.get_stats()["unique_documents"] == 1


def test_legacy_index_remains_readable_and_migrates_on_update(tmp_path):
    import pickle

    from src.vector_store import FAISSVectorStore

    index = tmp_path / "legacy"
    metadata_path = index.with_name(index.name + "_metadata.pkl")
    legacy_document = {
        "chunk_id": "legacy_chunk_0",
        "text": "Existing passage",
        "embedding": np.array([1, 0], dtype=np.float32),
        "metadata": {"document_id": "legacy"},
    }
    with metadata_path.open("wb") as file:
        pickle.dump({"dimension": 2, "documents": [legacy_document]}, file)

    store = FAISSVectorStore(dimension=2, index_path=index)
    assert store.search(np.array([1, 0]), document_filter="legacy")[0].text == "Existing passage"
    store.save_index()

    assert not metadata_path.exists()
    assert FAISSVectorStore(dimension=2, index_path=index).get_document_ids() == ["legacy"]


def test_failed_snapshot_write_preserves_the_previous_index(tmp_path, monkeypatch):
    from src.chunking import TextChunk
    from src.vector_store import FAISSVectorStore

    index = tmp_path / "test-index"
    store = FAISSVectorStore(dimension=2, index_path=index)
    store.add_documents(
        [TextChunk("Existing", 0, 8, "existing", {"document_id": "original"})],
        [np.array([1, 0], dtype=np.float32)],
    )
    store.save_index()
    store.delete_document("original")

    def interrupted(file, **kwargs):
        file.write(b"incomplete snapshot")
        raise OSError("test write failure")

    monkeypatch.setattr(np, "savez_compressed", interrupted)
    with pytest.raises(OSError, match="test write failure"):
        store.save_index()

    assert FAISSVectorStore(dimension=2, index_path=index).get_document_ids() == ["original"]
    assert list(tmp_path.iterdir()) == [store.snapshot_path]
