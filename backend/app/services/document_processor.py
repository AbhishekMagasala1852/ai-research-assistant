"""
This is like teaching the assistant how to read documents.
"""

import os
from typing import List, Dict
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from loguru import logger
from ..core.config import settings

class DocumentProcessor:
    """
    The DocumentProcessor reads documents and stores them in the vector database.
    """
    
    def __init__(self):
        # Initialize the embedding model
        self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        
        # Initialize the vector database
        self.vector_db = chromadb.PersistentClient(path=settings.VECTOR_DB_PATH)
        
        # Create or get collection
        self.collection = self.vector_db.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def extract_text_from_pdf(self, file_path: str) -> Dict[str, any]:
        """
        Extract text from PDF file.
        """
        try:
            text_by_page = []
            total_text = ""
            
            with open(file_path, 'rb') as file:
                pdf_reader = PdfReader(file)
                total_pages = len(pdf_reader.pages)
                
                for page_num, page in enumerate(pdf_reader.pages, 1):
                    page_text = page.extract_text()
                    if page_text:
                        text_by_page.append({
                            "page": page_num,
                            "text": page_text
                        })
                        total_text += page_text
            
            return {
                "text": total_text,
                "pages": text_by_page,
                "total_pages": total_pages
            }
            
        except Exception as e:
            logger.error(f"Error extracting text: {e}")
            raise
    
    def chunk_text(self, text: str, metadata: Dict) -> List[Dict]:
        """
        Split text into chunks.
        """
        chunks = []
        raw_chunks = self.text_splitter.split_text(text)
        
        for i, chunk in enumerate(raw_chunks):
            chunks.append({
                "content": chunk,
                "metadata": {
                    **metadata,
                    "chunk_index": i,
                    "total_chunks": len(raw_chunks)
                }
            })
        
        return chunks
    
    def generate_embeddings(self, chunks: List[Dict]) -> List[Dict]:
        """
        Generate embeddings for chunks.
        """
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.embedding_model.encode(texts)
        
        for i, chunk in enumerate(chunks):
            chunk["embedding"] = embeddings[i].tolist()
        
        return chunks
    
    def store_chunks(self, chunks: List[Dict], document_id: str) -> int:
        """
        Store chunks in vector database.
        """
        try:
            documents = [chunk["content"] for chunk in chunks]
            embeddings = [chunk["embedding"] for chunk in chunks]
            
            metadatas = []
            for i, chunk in enumerate(chunks):
                meta = {
                    **chunk["metadata"],
                    "document_id": document_id,
                    "chunk_id": f"{document_id}_{i}",
                    "page": 1
                }
                metadatas.append(meta)
            
            ids = [f"{document_id}_{i}" for i in range(len(chunks))]
            
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            
            return len(chunks)
            
        except Exception as e:
            logger.error(f"Error storing chunks: {e}")
            raise
    
    def process_document(self, file_path: str, document_id: str) -> Dict:
        """
        Main processing pipeline.
        """
        logger.info(f"Processing document: {document_id}")
        
        # Step 1: Extract text
        extracted = self.extract_text_from_pdf(file_path)
        logger.info(f"Extracted {extracted['total_pages']} pages")
        
        if not extracted['text']:
            raise ValueError("No text could be extracted from the PDF")
        
        # Step 2: Create chunks
        metadata = {
            "document_id": document_id,
            "total_pages": extracted['total_pages']
        }
        chunks = self.chunk_text(extracted['text'], metadata)
        logger.info(f"Created {len(chunks)} chunks")
        
        # Step 3: Generate embeddings
        chunks = self.generate_embeddings(chunks)
        
        # Step 4: Store in vector database
        chunk_count = self.store_chunks(chunks, document_id)
        logger.info(f"Stored {chunk_count} chunks in vector DB")
        
        return {
            "total_pages": extracted['total_pages'],
            "total_chunks": chunk_count,
            "chunks": chunks
        }