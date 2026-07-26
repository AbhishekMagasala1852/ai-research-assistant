"""
RAG (Retrieval-Augmented Generation) Service.
This is like the smart assistant that answers questions!
"""

import os
from typing import List, Dict, Optional
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from loguru import logger
from ..core.config import settings

class RAGService:
    """
    The RAG Service combines:
    1. Retrieval (finding relevant info)
    2. Generation (creating answers)
    """
    
    def __init__(self):
        # Initialize OpenAI client
        self.client = None
        if settings.OPENAI_API_KEY and settings.OPENAI_API_KEY != "your_openai_api_key_here":
            try:
                self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI client: {e}")
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        
        # Initialize vector database
        self.vector_db = chromadb.PersistentClient(path=settings.VECTOR_DB_PATH)
        try:
            self.collection = self.vector_db.get_collection("documents")
        except:
            logger.warning("No documents collection found. Please upload some documents first.")
            self.collection = None
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search for relevant chunks.
        """
        if not self.collection:
            return []
        
        try:
            # Convert question to embedding
            query_embedding = self.embedding_model.encode(query).tolist()
            
            # Search in vector database
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            
            # Format results
            chunks = []
            if results['documents'] and len(results['documents'][0]) > 0:
                for i, doc in enumerate(results['documents'][0]):
                    chunks.append({
                        "content": doc,
                        "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                        "distance": results['distances'][0][i] if results['distances'] else None
                    })
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error searching: {e}")
            return []
    
    def generate_answer(self, query: str, context_chunks: List[Dict]) -> Dict:
        """
        Generate answer based on context.
        """
        if not context_chunks:
            return {
                "answer": "I couldn't find any relevant information in the available documents to answer your question.",
                "sources": [],
                "context": []
            }
        
        # Try using OpenAI if available
        try:
            if self.client:
                # Prepare context
                context_text = "\n\n".join([
                    f"Document: {chunk['metadata'].get('document_id', 'Unknown')}\n"
                    f"Page: {chunk['metadata'].get('page', 'Unknown')}\n"
                    f"Content: {chunk['content']}"
                    for chunk in context_chunks
                ])
                
                # Prepare prompt
                prompt = f"""
    You are an AI research assistant. Answer the user's question based ONLY on the provided context.
    If the answer cannot be found in the context, say "I cannot find this information in the available documents."

    Context:
    {context_text}

    Question: {query}

    Answer:"""
                
                # Generate answer using OpenAI
                response = self.client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a helpful research assistant that answers questions based on provided documents."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,
                    max_tokens=500
                )
                
                answer = response.choices[0].message.content
                
                # Extract sources
                sources = [
                    {
                        "document_id": chunk["metadata"].get("document_id", "Unknown"),
                        "page": chunk["metadata"].get("page", "Unknown"),
                        "chunk_id": chunk["metadata"].get("chunk_id", "Unknown")
                    }
                    for chunk in context_chunks
                ]
                
                return {
                    "answer": answer,
                    "sources": sources,
                    "context": [chunk["content"] for chunk in context_chunks]
                }
        except Exception as e:
            logger.warning(f"OpenAI error, falling back to document excerpts: {e}")
        
        # Fallback: Return document excerpts without OpenAI
        context_text = "\n\n".join([
            f"Document: {chunk['metadata'].get('document_id', 'Unknown')}\n"
            f"Page: {chunk['metadata'].get('page', 'Unknown')}\n"
            f"Content: {chunk['content']}"
            for chunk in context_chunks
        ])
        
        return {
            "answer": f"Based on the documents, here's what I found:\n\n{context_text}",
            "sources": [
                {
                    "document_id": chunk["metadata"].get("document_id", "Unknown"),
                    "page": chunk["metadata"].get("page", "Unknown"),
                    "chunk_id": chunk["metadata"].get("chunk_id", "Unknown")
                }
                for chunk in context_chunks
            ],
            "context": [chunk["content"] for chunk in context_chunks]
        }
    
    def answer_question(self, query: str, top_k: int = 5) -> Dict:
        """
        Complete RAG pipeline: Search + Generate Answer.
        """
        # Step 1: Search
        chunks = self.search(query, top_k)
        
        # Step 2: Generate answer
        result = self.generate_answer(query, chunks)
        
        return result
    