# AI Research & Knowledge Assistant

An intelligent AI-powered research assistant that helps organizations manage, search, and extract insights from their technical documents.

## Features

- 📄 **Document Management** - Upload, store, and manage PDF documents
- 🔍 **Semantic Search** - Find information using meaning-based search
- 🤖 **RAG Question Answering** - Get accurate answers with citations
- 🏷️ **Document Classification** - Automatically categorize documents using TensorFlow
- 📊 **Analytics Dashboard** - Track document usage and statistics
- 🌐 **Web Interface** - Beautiful, user-friendly interface
- 📖 **REST API** - Well-documented API with Swagger UI

## Technology Stack

- **Backend:** FastAPI, Python
- **AI/ML:** Sentence Transformers, TensorFlow, ChromaDB
- **Frontend:** HTML, CSS, JavaScript
- **Vector Database:** ChromaDB
- **LLM:** OpenAI GPT (optional)

## Setup Instructions

1. Clone the repository
2. Create virtual environment: `python -m venv venv`
3. Activate: `venv\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r backend/requirements.txt`
5. Create `.env` file with your OpenAI API key
6. Start backend: `cd backend && python run.py`
7. Start frontend: `cd frontend && python -m http.server 3000`
8. Open browser: `http://localhost:3000`

## API Documentation

Swagger UI is available at: `http://localhost:8000/docs`

## Screenshots

[https://drive.google.com/file/d/1J8nKJeqRN02kFGoH6BLAKciTJfQgaxwT/view?usp=drivesdk]

## Video Demonstration

[[Add your video link here](https://drive.google.com/file/d/1J8nKJeqRN02kFGoH6BLAKciTJfQgaxwT/view?usp=drivesdk)]

## Author

Abhishek Magasala

## License

MIT
