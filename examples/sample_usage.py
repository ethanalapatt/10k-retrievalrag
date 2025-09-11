#!/usr/bin/env python3
"""
Sample usage examples for the AI Research Copilot.

This script demonstrates how to use the core functionality programmatically
without the Streamlit interface.
"""

import os
import sys
sys.path.append('.')

from src.ingest import create_sec_ingester
from src.query import create_query_manager
from src.vector_store import VectorStoreManager

def example_document_ingestion():
    """Example: Ingest a 10-K filing programmatically."""
    print("📁 Document Ingestion Example")
    print("=" * 50)
    
    # Initialize SEC filing ingester
    sec_ingester = create_sec_ingester()
    
    # Example: Ingest Apple's 10-K filing
    # Note: You would need to download the actual PDF file
    pdf_path = "examples/sample_10k.pdf"
    
    if os.path.exists(pdf_path):
        try:
            document_id = sec_ingester.ingest_10k_filing(
                file_path=pdf_path,
                ticker="AAPL",
                fiscal_year="2023",
                filing_date="2023-11-03"
            )
            print(f"✅ Successfully ingested document: {document_id}")
        except Exception as e:
            print(f"❌ Error ingesting document: {e}")
    else:
        print(f"⚠️  Sample PDF not found at {pdf_path}")
        print("   Download a 10-K PDF and place it in the examples/ directory")

def example_querying():
    """Example: Query documents programmatically."""
    print("\n🤖 Querying Example")
    print("=" * 50)
    
    # Initialize query manager
    query_manager = create_query_manager()
    
    # Check if we have any documents
    vector_store = VectorStoreManager()
    stats = vector_store.get_stats()
    
    if stats["total_chunks"] == 0:
        print("⚠️  No documents found. Please ingest documents first.")
        return
    
    print(f"📊 Found {stats['unique_documents']} documents with {stats['total_chunks']} chunks")
    
    # Example queries
    queries = [
        "What are the main business risks?",
        "Summarize the revenue growth strategy",
        "What competitive advantages does the company have?"
    ]
    
    for query in queries:
        print(f"\n❓ Query: {query}")
        try:
            result = query_manager.ask_question(query)
            print(f"🤖 Answer: {result['answer'][:200]}...")
            print(f"📚 Sources: {len(result['sources'])} relevant chunks found")
        except Exception as e:
            print(f"❌ Error: {e}")

def example_conversation():
    """Example: Conversational querying with context."""
    print("\n💬 Conversation Example")
    print("=" * 50)
    
    query_manager = create_query_manager()
    session_id = "example_session"
    
    # Conversation flow
    conversation = [
        "What are the main business segments?",
        "Which segment generates the most revenue?",
        "What are the growth trends for that segment?",
        "What risks affect this segment specifically?"
    ]
    
    for i, question in enumerate(conversation, 1):
        print(f"\n{i}. Question: {question}")
        try:
            result = query_manager.chat(question, session_id)
            print(f"   Answer: {result['answer'][:150]}...")
        except Exception as e:
            print(f"   ❌ Error: {e}")

def example_document_management():
    """Example: Document management operations."""
    print("\n📋 Document Management Example")
    print("=" * 50)
    
    vector_store = VectorStoreManager()
    stats = vector_store.get_stats()
    
    print(f"📊 Vector Store Statistics:")
    print(f"   Total documents: {stats['unique_documents']}")
    print(f"   Total chunks: {stats['total_chunks']}")
    print(f"   Document IDs: {stats['document_ids']}")
    
    # Example: Get summary for each document
    if stats['document_ids']:
        query_manager = create_query_manager()
        
        for doc_id in stats['document_ids'][:2]:  # Limit to first 2 documents
            print(f"\n📄 Document: {doc_id}")
            try:
                summary = query_manager.get_document_summary(doc_id, focus="key highlights")
                print(f"   Summary: {summary['summary'][:200]}...")
            except Exception as e:
                print(f"   ❌ Error generating summary: {e}")

def example_batch_processing():
    """Example: Process multiple documents in batch."""
    print("\n🔄 Batch Processing Example")
    print("=" * 50)
    
    # List of example documents (you would provide actual paths)
    sample_documents = [
        {"path": "examples/aapl_10k_2023.pdf", "ticker": "AAPL", "year": "2023"},
        {"path": "examples/msft_10k_2023.pdf", "ticker": "MSFT", "year": "2023"},
        {"path": "examples/googl_10k_2023.pdf", "ticker": "GOOGL", "year": "2023"},
    ]
    
    sec_ingester = create_sec_ingester()
    
    for doc_info in sample_documents:
        if os.path.exists(doc_info["path"]):
            try:
                document_id = sec_ingester.ingest_10k_filing(
                    file_path=doc_info["path"],
                    ticker=doc_info["ticker"],
                    fiscal_year=doc_info["year"]
                )
                print(f"✅ Processed {doc_info['ticker']}: {document_id}")
            except Exception as e:
                print(f"❌ Failed to process {doc_info['ticker']}: {e}")
        else:
            print(f"⚠️  File not found: {doc_info['path']}")

def example_comparative_analysis():
    """Example: Compare multiple companies."""
    print("\n⚖️  Comparative Analysis Example")
    print("=" * 50)
    
    query_manager = create_query_manager()
    vector_store = VectorStoreManager()
    doc_ids = vector_store.get_stats()["document_ids"]
    
    if len(doc_ids) < 2:
        print("⚠️  Need at least 2 documents for comparison")
        return
    
    # Compare business risks across companies
    try:
        comparison = query_manager.query_manager.engine.compare_documents(
            document_ids=doc_ids[:2],
            comparison_aspect="business risks and challenges"
        )
        
        print(f"📊 Comparison Results:")
        print(f"   {comparison.answer[:300]}...")
        print(f"   Based on {len(comparison.sources)} source documents")
        
    except Exception as e:
        print(f"❌ Comparison failed: {e}")

def main():
    """Run all examples."""
    print("🚀 AI Research Copilot - Usage Examples")
    print("=" * 60)
    
    # Check environment
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: OPENAI_API_KEY not set. Some features may not work.")
        print("   Set your API key in .env file for full functionality.")
    
    # Run examples
    examples = [
        example_document_ingestion,
        example_querying,
        example_conversation,
        example_document_management,
        example_batch_processing,
        example_comparative_analysis,
    ]
    
    for example_func in examples:
        try:
            example_func()
        except KeyboardInterrupt:
            print("\n👋 Examples interrupted by user")
            break
        except Exception as e:
            print(f"\n❌ Example failed: {e}")
    
    print("\n✨ Examples completed!")
    print("💡 Try running the Streamlit app: streamlit run app.py")

if __name__ == "__main__":
    main()