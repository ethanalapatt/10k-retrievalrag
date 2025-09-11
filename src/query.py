"""RAG query pipeline for answering questions about SEC filings and research papers."""

import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from openai import OpenAI

from .config import config
from .embeddings import create_embedding_generator
from .vector_store import VectorStoreManager, SearchResult

@dataclass
class QueryResult:
    """Result from RAG query."""
    question: str
    answer: str
    sources: List[Dict[str, Any]]
    model_used: str
    token_usage: Optional[Dict[str, int]] = None

@dataclass
class ConversationHistory:
    """Conversation history for context-aware queries."""
    messages: List[Dict[str, str]]
    document_context: Optional[str] = None

class RAGQueryEngine:
    """Retrieval-Augmented Generation query engine."""
    
    def __init__(self, model_name: str = None):
        """
        Initialize RAG query engine.
        
        Args:
            model_name: LLM model to use for generation
        """
        self.model_name = model_name or config.llm_model
        self.embedding_generator = create_embedding_generator()
        self.vector_store = VectorStoreManager()
        self.openai_client = OpenAI(api_key=config.openai_api_key)
        
        # Conversation histories per document/session
        self.conversations: Dict[str, ConversationHistory] = {}
    
    def query(self, question: str, document_filter: Optional[str] = None, 
              top_k: int = None, conversation_id: str = "default") -> QueryResult:
        """
        Answer a question using RAG pipeline.
        
        Args:
            question: User's natural language question
            document_filter: Optional document ID to filter results
            top_k: Number of context chunks to retrieve
            conversation_id: ID for conversation history tracking
            
        Returns:
            QueryResult with answer and sources
        """
        top_k = top_k or config.top_k
        
        # Generate embedding for the question
        print(f"Processing query: {question}")
        question_embedding = self.embedding_generator.generate_embedding(question)
        
        # Retrieve relevant context
        search_results = self.vector_store.search_similar(
            query_embedding=question_embedding.embedding,
            top_k=top_k
        )
        
        # Filter by document if specified
        if document_filter:
            search_results = [
                result for result in search_results 
                if result.metadata.get("document_id") == document_filter
            ]
        
        if not search_results:
            return QueryResult(
                question=question,
                answer="I don't have any relevant information to answer this question. Please make sure documents have been uploaded and processed.",
                sources=[],
                model_used=self.model_name
            )
        
        # Format context for LLM
        context = self._format_context(search_results)
        
        # Get conversation history
        conversation = self.conversations.get(conversation_id, ConversationHistory(messages=[]))
        
        # Generate answer using LLM
        answer, token_usage = self._generate_answer(question, context, conversation)
        
        # Update conversation history
        self._update_conversation(conversation_id, question, answer, context)
        
        # Format sources
        sources = self._format_sources(search_results)
        
        print(f"Generated answer with {len(sources)} sources")
        
        return QueryResult(
            question=question,
            answer=answer,
            sources=sources,
            model_used=self.model_name,
            token_usage=token_usage
        )
    
    def query_with_conversation(self, question: str, conversation_id: str = "default", 
                              document_filter: Optional[str] = None) -> QueryResult:
        """
        Query with conversation context for follow-up questions.
        
        Args:
            question: User's question
            conversation_id: ID for conversation tracking
            document_filter: Optional document filter
            
        Returns:
            QueryResult with context-aware answer
        """
        return self.query(question, document_filter, conversation_id=conversation_id)
    
    def summarize_document(self, document_id: str, focus_area: str = None) -> QueryResult:
        """
        Generate a summary of a specific document.
        
        Args:
            document_id: ID of document to summarize
            focus_area: Optional focus area (e.g., "risks", "revenue", "strategy")
            
        Returns:
            QueryResult with document summary
        """
        if focus_area:
            question = f"Provide a comprehensive summary of {focus_area} from this document."
        else:
            question = "Provide a comprehensive summary of this document."
        
        return self.query(question, document_filter=document_id, top_k=10)
    
    def compare_documents(self, document_ids: List[str], comparison_aspect: str) -> QueryResult:
        """
        Compare multiple documents on a specific aspect.
        
        Args:
            document_ids: List of document IDs to compare
            comparison_aspect: What to compare (e.g., "financial performance", "risks")
            
        Returns:
            QueryResult with comparison analysis
        """
        question = f"Compare and contrast {comparison_aspect} across these documents."
        
        # Get relevant chunks from all specified documents
        question_embedding = self.embedding_generator.generate_embedding(question)
        
        all_results = []
        for doc_id in document_ids:
            doc_results = self.vector_store.search_similar(
                query_embedding=question_embedding.embedding,
                top_k=5  # Fewer per document to keep context manageable
            )
            # Filter for this document
            doc_results = [r for r in doc_results if r.metadata.get("document_id") == doc_id]
            all_results.extend(doc_results)
        
        if not all_results:
            return QueryResult(
                question=question,
                answer="I don't have relevant information from the specified documents to make this comparison.",
                sources=[],
                model_used=self.model_name
            )
        
        # Format context and generate answer
        context = self._format_context(all_results)
        answer, token_usage = self._generate_answer(question, context)
        sources = self._format_sources(all_results)
        
        return QueryResult(
            question=question,
            answer=answer,
            sources=sources,
            model_used=self.model_name,
            token_usage=token_usage
        )
    
    def get_conversation_history(self, conversation_id: str = "default") -> List[Dict[str, str]]:
        """Get conversation history for a session."""
        conversation = self.conversations.get(conversation_id, ConversationHistory(messages=[]))
        return conversation.messages
    
    def clear_conversation(self, conversation_id: str = "default") -> None:
        """Clear conversation history for a session."""
        if conversation_id in self.conversations:
            del self.conversations[conversation_id]
    
    def _format_context(self, search_results: List[SearchResult]) -> str:
        """Format search results into context for LLM."""
        context_parts = []
        
        for i, result in enumerate(search_results, 1):
            # Include metadata for better context
            doc_info = ""
            if "filename" in result.metadata:
                doc_info += f"Document: {result.metadata['filename']}"
            if "ticker" in result.metadata and result.metadata["ticker"]:
                doc_info += f" (Ticker: {result.metadata['ticker']})"
            if "document_type" in result.metadata:
                doc_info += f" [Type: {result.metadata['document_type']}]"
            
            context_part = f"--- Source {i} ---\n"
            if doc_info:
                context_part += f"{doc_info}\n"
            context_part += f"Content: {result.text}\n"
            context_part += f"Relevance Score: {result.score:.3f}\n"
            
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def _generate_answer(self, question: str, context: str, 
                        conversation: ConversationHistory = None) -> tuple[str, Dict[str, int]]:
        """Generate answer using OpenAI LLM."""
        
        # Build system prompt
        system_prompt = """You are an expert financial analyst and research assistant specializing in SEC filings and corporate documents. Your task is to provide accurate, insightful answers based on the provided document context.

Guidelines:
1. Base your answers strictly on the provided context from the documents
2. If the context doesn't contain enough information, say so clearly
3. Cite specific information with phrases like "According to the document" or "The filing states"
4. For financial data, include specific numbers and timeframes when available
5. Highlight key risks, opportunities, and important business insights
6. Be concise but comprehensive
7. If asked about trends or comparisons, focus on what's explicitly stated in the documents

Remember: Only use information from the provided context. Do not make assumptions or add external knowledge."""

        # Build messages
        messages = [{"role": "system", "content": system_prompt}]
        
        # Add conversation history if available
        if conversation and conversation.messages:
            # Add last few exchanges for context (limit to avoid token overflow)
            recent_messages = conversation.messages[-6:]  # Last 3 Q&A pairs
            messages.extend(recent_messages)
        
        # Add current question with context
        user_message = f"""Based on the following document context, please answer this question:

Question: {question}

Context from documents:
{context}

Please provide a comprehensive answer based on the information in the context."""

        messages.append({"role": "user", "content": user_message})
        
        try:
            response = self.openai_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.1,  # Low temperature for factual responses
                max_tokens=1000,  # Reasonable limit for answers
            )
            
            answer = response.choices[0].message.content
            token_usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
            
            return answer, token_usage
            
        except Exception as e:
            error_answer = f"I encountered an error while generating the answer: {str(e)}"
            return error_answer, {}
    
    def _format_sources(self, search_results: List[SearchResult]) -> List[Dict[str, Any]]:
        """Format search results as source citations."""
        sources = []
        
        for i, result in enumerate(search_results, 1):
            source = {
                "source_id": i,
                "chunk_id": result.chunk_id,
                "text_preview": result.text[:200] + "..." if len(result.text) > 200 else result.text,
                "relevance_score": round(result.score, 3),
                "metadata": {
                    "document_id": result.metadata.get("document_id"),
                    "filename": result.metadata.get("filename"),
                    "ticker": result.metadata.get("ticker"),
                    "document_type": result.metadata.get("document_type"),
                    "chunk_index": result.metadata.get("chunk_index")
                }
            }
            sources.append(source)
        
        return sources
    
    def _update_conversation(self, conversation_id: str, question: str, 
                           answer: str, context: str) -> None:
        """Update conversation history."""
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = ConversationHistory(messages=[])
        
        conversation = self.conversations[conversation_id]
        
        # Add Q&A pair
        conversation.messages.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer}
        ])
        
        # Update document context (keep most recent)
        conversation.document_context = context
        
        # Limit conversation length to prevent token overflow
        max_messages = 20  # 10 Q&A pairs
        if len(conversation.messages) > max_messages:
            conversation.messages = conversation.messages[-max_messages:]

class QueryManager:
    """High-level interface for query operations."""
    
    def __init__(self):
        """Initialize query manager."""
        self.engine = RAGQueryEngine()
    
    def ask_question(self, question: str, document_filter: Optional[str] = None) -> Dict[str, Any]:
        """
        Ask a question and get a structured response.
        
        Args:
            question: User's question
            document_filter: Optional document ID filter
            
        Returns:
            Dictionary with question, answer, and sources
        """
        result = self.engine.query(question, document_filter)
        
        return {
            "question": result.question,
            "answer": result.answer,
            "sources": result.sources,
            "model_used": result.model_used,
            "token_usage": result.token_usage
        }
    
    def chat(self, question: str, session_id: str = "default") -> Dict[str, Any]:
        """
        Chat with context awareness.
        
        Args:
            question: User's question
            session_id: Session ID for conversation tracking
            
        Returns:
            Dictionary with response and conversation history
        """
        result = self.engine.query_with_conversation(question, session_id)
        history = self.engine.get_conversation_history(session_id)
        
        return {
            "question": result.question,
            "answer": result.answer,
            "sources": result.sources,
            "conversation_history": history,
            "model_used": result.model_used
        }
    
    def get_document_summary(self, document_id: str, focus: str = None) -> Dict[str, Any]:
        """Get a summary of a specific document."""
        result = self.engine.summarize_document(document_id, focus)
        
        return {
            "document_id": document_id,
            "focus_area": focus,
            "summary": result.answer,
            "sources": result.sources,
            "model_used": result.model_used
        }

def create_query_engine() -> RAGQueryEngine:
    """Factory function to create RAG query engine."""
    return RAGQueryEngine()

def create_query_manager() -> QueryManager:
    """Factory function to create query manager."""
    return QueryManager()