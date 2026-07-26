"""
Run this file to start your research assistant!
"""

import uvicorn
from app.core.config import settings

if __name__ == "__main__":
    print("🚀 Starting AI Research & Knowledge Assistant")
    print(f"📚 API will be available at: http://{settings.API_HOST}:{settings.API_PORT}")
    print(f"📖 API Documentation: http://{settings.API_HOST}:{settings.API_PORT}/docs")
    print("\nPress CTRL+C to stop the server")
    
    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.API_DEBUG
    )