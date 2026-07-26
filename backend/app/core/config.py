"""
This is like the settings book for our assistant.
Think of it as the main control panel.
"""

from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    """Main settings for our application"""
    
    # API Settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_DEBUG: bool = True
    
    # OpenAI Settings
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_MODEL: str = "gpt-3.5-turbo"
    
    # Vector Database
    VECTOR_DB_PATH: str = "./backend/vector_db"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Document Processing
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    
    # Classification Model
    MODEL_PATH: str = "./backend/data/models/classifier.h5"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

# Create a settings object that we'll use everywhere
settings = Settings()