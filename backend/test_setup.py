"""
Simple test to check if everything is set up correctly
"""

print("🧪 Testing your AI Research Assistant setup...")

try:
    # Test imports
    print("1. Testing imports...")
    from app.core.config import settings
    print("   ✅ Configuration loaded successfully")
    
    from app.models.document import Document, ProcessingStatus
    print("   ✅ Document models loaded successfully")
    
    from app.services.document_processor import DocumentProcessor
    print("   ✅ Document processor loaded successfully")
    
    print("\n🎉 All imports working! Your setup is correct!")
    print(f"\n📝 Your settings:")
    print(f"   - API Host: {settings.API_HOST}")
    print(f"   - API Port: {settings.API_PORT}")
    print(f"   - Vector DB Path: {settings.VECTOR_DB_PATH}")
    print(f"   - Embedding Model: {settings.EMBEDDING_MODEL}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("\nPlease check that:")
    print("1. You have installed all packages (pip install -r backend/requirements.txt)")
    print("2. Your .env file has all the settings")
    