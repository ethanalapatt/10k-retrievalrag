# AI Research Copilot 📊

A lightweight **Retrieval-Augmented Generation (RAG)** system for SEC filings and research papers. Upload 10-K PDFs, parse them into chunks, embed them in a vector database, and ask natural language questions to get AI-powered insights with source citations.

## ✨ Features

- **PDF Document Ingestion**: Upload and process SEC 10-K filings and research papers
- **Smart Text Chunking**: Intelligent document segmentation with overlap for context preservation
- **Vector Search**: FAISS-powered similarity search for relevant context retrieval
- **AI-Powered Q&A**: OpenAI GPT models for comprehensive answer generation
- **Source Citations**: Every answer includes relevant document excerpts with relevance scores
- **Conversation History**: Context-aware follow-up questions within sessions
- **Document Management**: Upload, view, and remove documents through intuitive interface
- **Multi-Document Analysis**: Compare information across multiple filings

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Streamlit     │    │   RAG Pipeline   │    │  Vector Store   │
│   Frontend      │───▶│                  │───▶│    (FAISS)      │
└─────────────────┘    │  1. Embed Query  │    └─────────────────┘
                       │  2. Search Docs  │              │
┌─────────────────┐    │  3. Generate     │              │
│   PDF Upload    │───▶│     Answer       │              │
│   & Processing  │    └──────────────────┘              │
└─────────────────┘             │                        │
        │                       ▼                        │
        ▼                ┌──────────────────┐             │
┌─────────────────┐      │   OpenAI LLM     │             │
│  Text Chunking  │      │   (GPT-4)        │             │
│   & Embedding   │───── │                  │             │
└─────────────────┘      └──────────────────┘             │
        │                                                 │
        └─────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
retrievalrag/
├── app.py                 # Streamlit frontend application
├── src/
│   ├── __init__.py
│   ├── config.py         # Configuration management
│   ├── ingest.py         # Document ingestion pipeline
│   ├── query.py          # RAG query engine
│   ├── vector_store.py   # FAISS vector database
│   ├── embeddings.py     # Embedding generation
│   └── chunking.py       # Text chunking utilities
├── data/
│   ├── uploads/          # Temporary uploaded files
│   ├── processed/        # Processed document metadata
│   └── vector_db/        # FAISS index files
├── requirements.txt      # Python dependencies
├── .env.example         # Environment variables template
└── README.md            # This file
```

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone <repository-url>
cd retrievalrag

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env file with your OpenAI API key
OPENAI_API_KEY=your_openai_api_key_here
```

**Required Environment Variables:**
- `OPENAI_API_KEY`: Your OpenAI API key for embeddings and LLM

**Optional Configuration:**
- `EMBEDDING_MODEL`: OpenAI embedding model (default: `text-embedding-3-small`)
- `LLM_MODEL`: LLM for answer generation (default: `gpt-4o-mini`)
- `CHUNK_SIZE`: Text chunk size in tokens (default: `1000`)
- `CHUNK_OVERLAP`: Overlap between chunks (default: `200`)
- `TOP_K`: Number of context chunks to retrieve (default: `5`)

### 3. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 📖 Usage Guide

### 1. Upload Documents

1. Navigate to the **"Upload"** tab
2. Click **"Choose a PDF file"** and select a 10-K filing
3. Optionally enter:
   - **Stock Ticker** (e.g., AAPL, MSFT)
   - **Fiscal Year** (e.g., 2023)
4. Click **"Process Document"**

The system will:
- Extract text from the PDF
- Split into overlapping chunks
- Generate embeddings
- Store in vector database

### 2. Ask Questions

1. Go to the **"Query"** tab
2. Select a document filter (optional)
3. Enter your question or use quick question buttons
4. Get AI-generated answers with source citations

**Example Questions:**
- "What are the main business risks mentioned in this filing?"
- "Summarize the company's revenue growth strategy"
- "What competitive challenges does the company face?"
- "Describe the regulatory environment"

### 3. Chat Interface

1. Use the **"Chat"** tab for conversational interactions
2. Ask follow-up questions that build on previous context
3. View full conversation history with sources

### 4. Document Management

1. **"Manage"** tab shows all uploaded documents
2. View document statistics and metadata
3. Remove documents when no longer needed

## 🛠️ Technical Details

### Document Processing Pipeline

1. **PDF Text Extraction**: Uses PyMuPDF (fitz) for robust PDF parsing
2. **Text Cleaning**: Removes headers, footers, and excessive whitespace
3. **Smart Chunking**: Sentence-aware chunking with configurable overlap
4. **Embedding Generation**: OpenAI text-embedding-3-small for semantic vectors
5. **Vector Storage**: FAISS IndexFlatIP for cosine similarity search

### RAG Query Pipeline

1. **Query Embedding**: Convert natural language question to vector
2. **Similarity Search**: Find top-K most relevant document chunks
3. **Context Assembly**: Format retrieved chunks with metadata
4. **Answer Generation**: GPT-4 generates comprehensive response
5. **Source Citation**: Include relevance scores and document excerpts

### Vector Database

- **FAISS**: Facebook AI Similarity Search for efficient vector operations
- **Cosine Similarity**: L2-normalized vectors for semantic similarity
- **Metadata Storage**: Separate pickle files for document metadata
- **Persistence**: Automatic save/load of indexes and metadata

## 🔧 Architecture Tradeoffs

### FAISS vs pgvector

**FAISS (Current Choice):**
- ✅ No external dependencies
- ✅ Fast setup and deployment
- ✅ Excellent performance for single-user scenarios
- ❌ No concurrent access support
- ❌ Manual persistence management

**pgvector (Alternative):**
- ✅ ACID transactions and concurrent access
- ✅ Built-in persistence and backup
- ✅ SQL query capabilities
- ❌ Requires PostgreSQL setup
- ❌ Additional infrastructure complexity

### Streamlit vs React + FastAPI

**Streamlit (Current Choice):**
- ✅ Rapid prototyping and development
- ✅ Built-in file upload and UI components
- ✅ Perfect for MVP and demos
- ❌ Limited customization options
- ❌ Session state management challenges

**React + FastAPI (Alternative):**
- ✅ Full UI customization control
- ✅ Better scalability and performance
- ✅ Separation of concerns
- ❌ Significantly more development time
- ❌ Complex deployment requirements

## 📊 Performance Considerations

### Embedding Models

| Model | Dimensions | Performance | Cost |
|-------|------------|-------------|------|
| text-embedding-3-small | 1536 | Fast | Low |
| text-embedding-3-large | 3072 | Better quality | Higher |
| sentence-transformers/* | 384-1024 | Local/Free | No API costs |

### Chunking Strategy

- **Chunk Size**: 1000 tokens balances context vs. precision
- **Overlap**: 200 tokens ensures context continuity
- **Sentence Boundaries**: Prevents mid-sentence cuts

### Cost Optimization

- Use `gpt-4o-mini` for cost-effective answers
- Batch embedding generation for multiple documents
- Local sentence-transformers for zero API costs

## 🔒 Security Notes

- API keys stored in environment variables only
- No API keys logged or committed to version control
- Uploaded files cleaned up after processing
- Local vector storage (no external data transmission)

## 🧪 Testing

```bash
# Install development dependencies
pip install pytest black flake8

# Run tests (when test files are added)
pytest tests/

# Format code
black src/ app.py

# Lint code
flake8 src/ app.py
```

## 🚀 Deployment Options

### Local Development
```bash
streamlit run app.py
```

### Docker Deployment
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Cloud Deployment
- **Streamlit Cloud**: Direct GitHub integration
- **AWS/Azure/GCP**: Container deployment with persistent storage
- **Heroku**: Simple git-based deployment

## 🔮 Future Enhancements

### Short Term
- [ ] Support for additional document formats (DOCX, TXT)
- [ ] Bulk document upload
- [ ] Export conversation history
- [ ] Document similarity analysis

### Medium Term
- [ ] PostgreSQL + pgvector integration
- [ ] Multi-tenant document isolation
- [ ] API endpoint for external integration
- [ ] Advanced filtering (date ranges, document types)

### Long Term
- [ ] React frontend with real-time updates
- [ ] Fine-tuned models for financial documents
- [ ] Advanced analytics and visualization
- [ ] Integration with SEC EDGAR API

## 🐛 Troubleshooting

### Common Issues

**Import Errors:**
```bash
pip install --upgrade -r requirements.txt
```

**FAISS Installation Issues:**
```bash
pip install faiss-cpu --no-cache-dir
```

**OpenAI API Errors:**
- Verify API key in `.env` file
- Check API quota and billing
- Ensure model names are correct

**Memory Issues with Large Documents:**
- Reduce `CHUNK_SIZE` in `.env`
- Process documents in smaller batches
- Use `text-embedding-3-small` instead of large models

### Debug Mode

Set environment variable for verbose logging:
```bash
export STREAMLIT_LOGGER_LEVEL=debug
streamlit run app.py
```

## 📜 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📞 Support

- Create an issue for bugs or feature requests
- Check existing issues for common problems
- Consult OpenAI documentation for API-related issues

---

**Built with ❤️ using Streamlit, OpenAI, and FAISS**