"""
This defines the shape of our documents.
Like a form that all documents must follow.
"""

from pydantic import BaseModel
from datetime import datetime
from typing import List, Optional
from enum import Enum

class ProcessingStatus(str, Enum):
    """Status of document processing"""
    PENDING = "pending"      # Waiting to start
    PROCESSING = "processing" # Currently being processed
    COMPLETED = "completed"   # Done processing
    FAILED = "failed"        # Something went wrong

class Document(BaseModel):
    """Document information structure"""
    id: str                    # Unique ID (like a library card number)
    name: str                  # Document name
    upload_timestamp: datetime # When it was uploaded
    total_pages: int          # Number of pages
    total_chunks: int         # Number of chunks
    processing_status: ProcessingStatus = ProcessingStatus.PENDING
    file_path: str            # Where it's stored
    category: Optional[str] = None  # Document category

class DocumentChunk(BaseModel):
    """A piece of a document"""
    id: str
    document_id: str
    content: str
    page_number: int
    chunk_index: int
    embedding: Optional[List[float]] = None