"""
Main application file.
This is like the control center of our research assistant!
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional
import uuid
import os
import shutil
from datetime import datetime
from loguru import logger

from .core.config import settings
from .services.document_processor import DocumentProcessor
from .services.rag_service import RAGService
from .services.classifier import DocumentClassifier

# Initialize FastAPI app
app = FastAPI(
    title="AI Research & Knowledge Assistant",
    description="An intelligent assistant for research documents",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
document_processor = DocumentProcessor()
rag_service = RAGService()
classifier = DocumentClassifier()

# In-memory storage
documents_db = {}

@app.get("/")
async def root():
    """Welcome page"""
    return {
        "message": "Welcome to AI Research & Knowledge Assistant!",
        "version": "1.0.0",
        "endpoints": [
            "/docs - API Documentation",
            "/upload - Upload documents",
            "/search - Search documents",
            "/ask - Ask questions",
            "/classify - Classify documents"
        ]
    }

@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload one or more documents."""
    results = []
    
    for file in files:
        doc_id = str(uuid.uuid4())
        
        # Save file
        file_path = f"./data/documents/{doc_id}_{file.filename}"
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process document
        try:
            result = document_processor.process_document(file_path, doc_id)
            
            # Classify document
            classification = classifier.predict(result["chunks"][0]["content"])
            
            # Store document info
            documents_db[doc_id] = {
                "id": doc_id,
                "name": file.filename,
                "upload_timestamp": datetime.now().isoformat(),
                "total_pages": result["total_pages"],
                "total_chunks": result["total_chunks"],
                "processing_status": "completed",
                "category": classification.get("category"),
                "file_path": file_path
            }
            
            results.append({
                "document_id": doc_id,
                "name": file.filename,
                "status": "success",
                "pages": result["total_pages"],
                "chunks": result["total_chunks"],
                "category": classification.get("category")
            })
            
        except Exception as e:
            logger.error(f"Error processing {file.filename}: {e}")
            results.append({
                "document_id": None,
                "name": file.filename,
                "status": "failed",
                "error": str(e)
            })
    
    return {"results": results}

@app.get("/documents")
async def list_documents():
    """List all uploaded documents"""
    return {
        "documents": list(documents_db.values()),
        "total": len(documents_db)
    }

@app.post("/ask")
async def ask_question(question: str, top_k: int = 5):
    """Ask a question about your documents."""
    if not documents_db:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Please upload some documents first."
        )
    
    result = rag_service.answer_question(question, top_k)
    
    # Add document details to sources
    sources_with_names = []
    for source in result.get("sources", []):
        doc_id = source.get("document_id", "")
        doc_info = documents_db.get(doc_id, {})
        sources_with_names.append({
            **source,
            "document_name": doc_info.get("name", "Unknown")
        })
    
    result["sources"] = sources_with_names
    
    return result

@app.post("/search")
async def semantic_search(query: str, top_k: int = 5):
    """Search for relevant information."""
    results = rag_service.search(query, top_k)
    
    formatted_results = []
    for chunk in results:
        doc_id = chunk["metadata"].get("document_id", "")
        doc_info = documents_db.get(doc_id, {})
        formatted_results.append({
            "content": chunk["content"],
            "document_id": doc_id,
            "document_name": doc_info.get("name", "Unknown"),
            "page": chunk["metadata"].get("page", 0),
            "relevance_score": 1 - chunk.get("distance", 0)
        })
    
    return {"results": formatted_results, "total": len(formatted_results)}

@app.post("/classify")
async def classify_document(file: UploadFile = File(...)):
    """Classify a document into a category."""
    temp_path = f"/tmp/{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    extracted = document_processor.extract_text_from_pdf(temp_path)
    result = classifier.predict(extracted["text"])
    
    os.remove(temp_path)
    
    return result

@app.get("/analytics")
async def get_analytics():
    """Get analytics about your documents."""
    total_chunks = sum(doc.get("total_chunks", 0) for doc in documents_db.values())
    
    categories = {}
    for doc in documents_db.values():
        cat = doc.get("category", "Uncategorized")
        categories[cat] = categories.get(cat, 0) + 1
    
    return {
        "total_documents": len(documents_db),
        "total_chunks": total_chunks,
        "categories": categories,
        "most_recent": sorted(
            documents_db.values(),
            key=lambda x: x.get("upload_timestamp", ""),
            reverse=True
        )[:5]
    }