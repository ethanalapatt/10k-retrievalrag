# AI Research Copilot

Ask questions about 10-K filings and research PDFs, then check the answer against the original passages. The Streamlit workspace indexes local PDFs with OpenAI embeddings and retrieves relevant pages with FAISS.

## Try it locally

Requires Python 3.11+ and an OpenAI API key for indexing and answering questions.

```bash
git clone https://github.com/ethanalapatt/10k-retrievalrag.git
cd 10k-retrievalrag
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows PowerShell, activate with `\.venv\Scripts\Activate.ps1` and copy the template with `Copy-Item .env.example .env`. Add your key to `OPENAI_API_KEY` in `.env`, then run:

```bash
streamlit run app.py
```

1. Open **Documents** and download the fictional sample filing, or choose a 10-K PDF with selectable text.
2. Index the PDF and return to **Research**. Choose a specific PDF under **Search scope** to limit retrieval to that document.
3. Ask “How did FY 2025 revenue change?” or “Which supplier risk does the filing describe?” Open **View sources** to inspect the numbered excerpts and their PDF pages.

## How it works

| Stage | Implementation |
| --- | --- |
| Index | PyMuPDF extracts text page by page. tiktoken bounds the size of overlapping passages. OpenAI embeds them, and FAISS indexes normalized vectors for cosine similarity. |
| Retrieve | The question is embedded and ranked against matching pages. Document scope is applied before choosing the best passages. |
| Answer | The chat model receives the selected excerpts and cites them by number. The interface displays the corresponding PDF page and passage. |

The app stores extracted text and vectors under `data/`. PDF text is sent to OpenAI for embeddings. Questions and retrieved excerpts are sent to OpenAI for answers. The app is designed for a trusted, single-process workspace with a shared index. Scanned PDFs need an OCR pass before upload. For uploads indexed before page tracking was added, remove and re-index the PDF to get page-level citations.

### Configuration

| Variable | Default |
| --- | --- |
| `OPENAI_API_KEY` | Required for indexing and answering |
| `EMBEDDING_MODEL` | `text-embedding-3-small` |
| `LLM_MODEL` | `gpt-4o-mini` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` tokens |
| `TOP_K` | `5` passages |
| `VECTOR_DB_PATH` | `data/vector_db` |

Use an empty index directory and re-index the PDFs when switching embedding models.

## Develop

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

Tests exercise real PDF extraction and vector search with mocked OpenAI calls. See [deployment](docs/DEPLOYMENT.md), [Python examples](examples/), and the [MIT license](LICENSE).
