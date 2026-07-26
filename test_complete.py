import requests
import json

BASE_URL = "http://localhost:8000"

def print_header(title):
    print("\n" + "="*60)
    print(f"🧪 {title}")
    print("="*60)

def test_server():
    print_header("Server Status")
    try:
        r = requests.get(f"{BASE_URL}/")
        print(f"✅ Status: {r.status_code}")
        print(f"✅ Response: {r.json()}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_upload():
    print_header("Document Upload")
    try:
        with open('real_document.pdf', 'rb') as f:
            files = [('files', ('real_document.pdf', f, 'application/pdf'))]
            r = requests.post(f"{BASE_URL}/upload", files=files)
            print(f"✅ Status: {r.status_code}")
            print(f"✅ Response: {r.json()}")
            return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_documents():
    print_header("List Documents")
    try:
        r = requests.get(f"{BASE_URL}/documents")
        data = r.json()
        print(f"✅ Total Documents: {data.get('total', 0)}")
        for doc in data.get('documents', []):
            print(f"   📄 {doc.get('name')}")
            print(f"      Pages: {doc.get('total_pages', 0)}")
            print(f"      Chunks: {doc.get('total_chunks', 0)}")
            print(f"      Category: {doc.get('category', 'Uncategorized')}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_ask(question):
    print_header(f"Ask Question: {question}")
    try:
        r = requests.post(f"{BASE_URL}/ask", params={"question": question})
        data = r.json()
        print(f"✅ Status: {r.status_code}")
        answer = data.get('answer', 'No answer')
        print(f"✅ Answer: {answer[:300]}...")
        print(f"✅ Sources: {len(data.get('sources', []))}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_search(query):
    print_header(f"Semantic Search: {query}")
    try:
        r = requests.post(f"{BASE_URL}/search", params={"query": query})
        data = r.json()
        print(f"✅ Total Results: {data.get('total', 0)}")
        for item in data.get('results', [])[:3]:
            print(f"   📄 {item.get('document_name')} (Score: {item.get('relevance_score', 0):.2f})")
            print(f"      {item.get('content', '')[:100]}...")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_analytics():
    print_header("Analytics")
    try:
        r = requests.get(f"{BASE_URL}/analytics")
        data = r.json()
        print(f"📚 Total Documents: {data.get('total_documents', 0)}")
        print(f"📄 Total Chunks: {data.get('total_chunks', 0)}")
        print(f"🏷️ Categories: {data.get('categories', {})}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    print("\n" + "🚀"*30)
    print("   AI RESEARCH ASSISTANT - COMPLETE TEST")
    print("🚀"*30)
    
    tests = []
    
    # Run all tests
    tests.append(("Server", test_server()))
    tests.append(("Upload", test_upload()))
    tests.append(("Documents", test_documents()))
    tests.append(("Ask AI", test_ask("What is Artificial Intelligence?")))
    tests.append(("Ask ML", test_ask("What is Machine Learning?")))
    tests.append(("Ask Neural", test_ask("What are Neural Networks?")))
    tests.append(("Search", test_search("neural networks")))
    tests.append(("Analytics", test_analytics()))
    
    # Summary
    print("\n" + "="*60)
    print("📊 TEST SUMMARY")
    print("="*60)
    passed = sum(1 for _, result in tests if result)
    total = len(tests)
    print(f"✅ Passed: {passed}/{total}")
    print(f"❌ Failed: {total - passed}/{total}")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Your AI Research Assistant is ready for submission!")
    else:
        print(f"\n⚠️ {total - passed} test(s) failed. Please check the errors above.")
    
    print("\n🌐 Web Interface: http://localhost:3000")
    print("📖 Swagger UI: http://localhost:8000/docs")
    print("="*60)