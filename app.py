"""Streamlit frontend for AI Research Copilot - SEC Filing RAG System."""

import streamlit as st
import pandas as pd
import os
from datetime import datetime
from typing import Optional, Dict, Any

# Import our modules
from src.ingest import create_ingester, create_sec_ingester
from src.query import create_query_manager
from src.vector_store import VectorStoreManager
from src.config import config

# Page configuration
st.set_page_config(
    page_title="AI Research Copilot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "query_manager" not in st.session_state:
    st.session_state.query_manager = create_query_manager()

if "ingester" not in st.session_state:
    st.session_state.ingester = create_ingester()

if "sec_ingester" not in st.session_state:
    st.session_state.sec_ingester = create_sec_ingester()

if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

def display_header():
    """Display the app header and description."""
    st.title("📊 AI Research Copilot")
    st.markdown("""
    **Retrieval-Augmented Generation (RAG) System for SEC Filings & Research Papers**
    
    Upload 10-K filings, ask natural language questions, and get AI-powered insights with source citations.
    """)
    
    # Display system status
    vector_store = VectorStoreManager()
    stats = vector_store.get_stats()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Documents Loaded", stats["unique_documents"])
    with col2:
        st.metric("Text Chunks", stats["total_chunks"])
    with col3:
        st.metric("Model", config.llm_model)

def document_upload_section():
    """Handle document upload and processing."""
    st.header("📁 Document Upload")
    
    with st.expander("Upload SEC Filing (PDF)", expanded=True):
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            help="Upload a 10-K filing or other SEC document in PDF format"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            ticker = st.text_input(
                "Stock Ticker (Optional)",
                placeholder="e.g., AAPL",
                help="Stock symbol for the company"
            ).upper()
        
        with col2:
            fiscal_year = st.text_input(
                "Fiscal Year (Optional)",
                placeholder="e.g., 2023",
                help="Fiscal year of the filing"
            )
        
        if uploaded_file is not None:
            st.write(f"**File:** {uploaded_file.name}")
            st.write(f"**Size:** {uploaded_file.size:,} bytes")
            
            # Auto-extract ticker if not provided
            if not ticker:
                extracted_ticker = st.session_state.sec_ingester.extract_ticker_from_filename(uploaded_file.name)
                if extracted_ticker:
                    st.info(f"Detected ticker: {extracted_ticker}")
                    ticker = extracted_ticker
            
            if st.button("🚀 Process Document", type="primary"):
                try:
                    with st.spinner("Processing document... This may take a few minutes."):
                        # Prepare metadata
                        metadata = {}
                        if ticker:
                            metadata["ticker"] = ticker
                        if fiscal_year:
                            metadata["fiscal_year"] = fiscal_year
                        metadata["document_type"] = "SEC_FILING"
                        
                        # Process the document
                        document_id = st.session_state.ingester.process_uploaded_file(
                            uploaded_file, metadata
                        )
                        
                        st.success(f"✅ Document processed successfully!")
                        st.info(f"Document ID: `{document_id}`")
                        
                        # Refresh stats
                        st.rerun()
                        
                except Exception as e:
                    st.error(f"❌ Error processing document: {str(e)}")
                    st.exception(e)

def query_interface():
    """Main query interface for asking questions."""
    st.header("🤖 Ask Questions")
    
    # Get available documents
    vector_store = VectorStoreManager()
    stats = vector_store.get_stats()
    document_ids = stats["document_ids"]
    
    if not document_ids:
        st.warning("⚠️ No documents loaded. Please upload a document first.")
        return
    
    # Document filter
    col1, col2 = st.columns([3, 1])
    with col1:
        document_filter = st.selectbox(
            "Filter by Document (Optional)",
            ["All Documents"] + document_ids,
            help="Limit search to a specific document"
        )
    
    with col2:
        if st.button("🗑️ Clear Chat"):
            st.session_state.conversation_history = []
            st.session_state.query_manager.engine.clear_conversation(st.session_state.current_session_id)
            st.rerun()
    
    # Question input
    question = st.text_area(
        "Enter your question:",
        placeholder="e.g., What are the main business risks mentioned in Apple's 10-K filing?",
        height=100,
        help="Ask questions about financial performance, business risks, strategy, etc."
    )
    
    # Quick question buttons
    st.markdown("**Quick Questions:**")
    quick_questions = [
        "Summarize the main business risks",
        "What is the company's revenue growth strategy?",
        "What are the key financial metrics?",
        "Describe the competitive landscape",
        "What are the regulatory challenges?"
    ]
    
    cols = st.columns(len(quick_questions))
    for i, q in enumerate(quick_questions):
        with cols[i]:
            if st.button(q, key=f"quick_{i}"):
                question = q
    
    if question and st.button("🔍 Ask Question", type="primary"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                # Determine document filter
                doc_filter = None if document_filter == "All Documents" else document_filter
                
                # Get answer
                result = st.session_state.query_manager.chat(
                    question, 
                    session_id=st.session_state.current_session_id
                )
                
                # Add to conversation history
                st.session_state.conversation_history.append({
                    "question": question,
                    "answer": result["answer"],
                    "sources": result["sources"],
                    "timestamp": datetime.now().strftime("%H:%M:%S")
                })
                
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Error processing question: {str(e)}")
                st.exception(e)

def display_conversation():
    """Display conversation history with sources."""
    if not st.session_state.conversation_history:
        st.info("💬 Ask a question to start the conversation!")
        return
    
    st.header("💬 Conversation")
    
    # Display conversation in reverse order (most recent first)
    for i, exchange in enumerate(reversed(st.session_state.conversation_history)):
        with st.container():
            st.markdown(f"**🕐 {exchange['timestamp']}**")
            
            # Question
            st.markdown(f"**❓ Question:** {exchange['question']}")
            
            # Answer
            st.markdown(f"**🤖 Answer:**")
            st.markdown(exchange['answer'])
            
            # Sources
            if exchange['sources']:
                with st.expander(f"📚 Sources ({len(exchange['sources'])} documents)", expanded=False):
                    for j, source in enumerate(exchange['sources'], 1):
                        st.markdown(f"**Source {j}** (Relevance: {source['relevance_score']:.3f})")
                        
                        # Source metadata
                        metadata = source['metadata']
                        if metadata.get('filename'):
                            st.markdown(f"📄 **File:** {metadata['filename']}")
                        if metadata.get('ticker'):
                            st.markdown(f"🏢 **Ticker:** {metadata['ticker']}")
                        if metadata.get('document_type'):
                            st.markdown(f"📋 **Type:** {metadata['document_type']}")
                        
                        # Text preview
                        st.markdown(f"**Preview:** {source['text_preview']}")
                        st.markdown("---")
            
            st.markdown("---")

def document_management():
    """Document management interface."""
    st.header("📋 Document Management")
    
    vector_store = VectorStoreManager()
    stats = vector_store.get_stats()
    
    if not stats["document_ids"]:
        st.info("No documents uploaded yet.")
        return
    
    # Display document statistics
    st.subheader("📊 Document Statistics")
    
    # Create a simple table of documents
    doc_data = []
    for doc_id in stats["document_ids"]:
        # Try to load metadata from processed files
        metadata_file = os.path.join(config.processed_dir, f"{doc_id}.json")
        if os.path.exists(metadata_file):
            import json
            with open(metadata_file, 'r') as f:
                data = json.load(f)
                metadata = data.get('metadata', {})
            
            doc_data.append({
                "Document ID": doc_id,
                "Filename": metadata.get('filename', 'Unknown'),
                "Ticker": metadata.get('ticker', 'N/A'),
                "Type": metadata.get('document_type', 'Unknown'),
                "Size (KB)": f"{metadata.get('file_size', 0) / 1024:.1f}" if metadata.get('file_size') else 'Unknown'
            })
        else:
            doc_data.append({
                "Document ID": doc_id,
                "Filename": "Unknown",
                "Ticker": "N/A",
                "Type": "Unknown",
                "Size (KB)": "Unknown"
            })
    
    if doc_data:
        df = pd.DataFrame(doc_data)
        st.dataframe(df, use_container_width=True)
        
        # Document removal
        st.subheader("🗑️ Remove Documents")
        doc_to_remove = st.selectbox(
            "Select document to remove:",
            [""] + stats["document_ids"]
        )
        
        if doc_to_remove and st.button("❌ Remove Document", type="secondary"):
            if st.session_state.ingester.remove_document(doc_to_remove):
                st.success(f"Document {doc_to_remove} removed successfully!")
                st.rerun()
            else:
                st.error("Failed to remove document.")

def sidebar_controls():
    """Sidebar with additional controls and settings."""
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model selection (informational for now)
        st.markdown(f"**LLM Model:** {config.llm_model}")
        st.markdown(f"**Embedding Model:** {config.embedding_model}")
        
        # Configuration
        st.subheader("🔧 Configuration")
        st.markdown(f"**Chunk Size:** {config.chunk_size} tokens")
        st.markdown(f"**Top-K Results:** {config.top_k}")
        
        # Quick actions
        st.subheader("🚀 Quick Actions")
        
        if st.button("📈 Generate Document Summary"):
            vector_store = VectorStoreManager()
            stats = vector_store.get_stats()
            
            if stats["document_ids"]:
                # Use the first document for demo
                doc_id = stats["document_ids"][0]
                with st.spinner("Generating summary..."):
                    try:
                        result = st.session_state.query_manager.get_document_summary(doc_id)
                        st.markdown("**Summary:**")
                        st.markdown(result["summary"])
                    except Exception as e:
                        st.error(f"Error generating summary: {e}")
            else:
                st.warning("No documents available for summary.")
        
        # System info
        st.subheader("ℹ️ System Info")
        vector_store = VectorStoreManager()
        stats = vector_store.get_stats()
        
        st.json({
            "Total Documents": stats["unique_documents"],
            "Total Chunks": stats["total_chunks"],
            "Session ID": st.session_state.current_session_id
        })

def main():
    """Main application function."""
    # Sidebar
    sidebar_controls()
    
    # Main content
    display_header()
    
    # Tabs for different functionalities
    tab1, tab2, tab3, tab4 = st.tabs(["📁 Upload", "🤖 Query", "💬 Chat", "📋 Manage"])
    
    with tab1:
        document_upload_section()
    
    with tab2:
        query_interface()
    
    with tab3:
        display_conversation()
    
    with tab4:
        document_management()
    
    # Footer
    st.markdown("---")
    st.markdown("**AI Research Copilot** - Built with Streamlit, OpenAI, and FAISS")

if __name__ == "__main__":
    main()