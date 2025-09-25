#!/usr/bin/env python3
"""
Test script to verify the new embedding model (gemini-embedding-exp) works correctly
"""

import sys
import os
import json
from dotenv import load_dotenv

# Add the current directory to path for imports
ROOT = os.path.dirname(__file__)
sys.path.insert(0, ROOT)

def test_embedding_model():
    """Test the new embedding model configuration"""
    print("🧪 Testing New Embedding Model Configuration")
    print("=" * 60)
    
    # Load environment variables
    load_dotenv()
    load_dotenv(os.path.join(ROOT, 'rag_age', '.env'))
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ GOOGLE_API_KEY not found in environment")
        return False
    
    print(f"✅ API Key loaded: {api_key[:10]}...{api_key[-4:]}")
    
    try:
        # Test the embedding model directly
        print("\n🔍 Testing embedding model directly...")
        
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        
        # Test the new embedding model
        print("📡 Testing models/gemini-embedding-exp...")
        
        # Use the embedding model
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-exp", 
            google_api_key=api_key
        )
        
        # Test with a simple text
        test_text = "This is a test of the new embedding model."
        print(f"🔤 Test text: {test_text}")
        
        embedding_vector = embeddings.embed_query(test_text)
        
        print(f"✅ Embedding successful!")
        print(f"📊 Vector dimension: {len(embedding_vector)}")
        print(f"📈 First 5 dimensions: {embedding_vector[:5]}")
        
        return True
        
    except Exception as e:
        error_msg = str(e)
        print(f"❌ Embedding test failed: {error_msg}")
        
        if "quota" in error_msg.lower() or "limit" in error_msg.lower():
            print("💡 This is still a quota issue. Try:")
            print("   - Waiting 24 hours")
            print("   - Using a different API key")
            print("   - Upgrading to paid plan")
        
        return False

def test_vector_store_with_new_model():
    """Test the vector store with the new embedding model"""
    print("\n🗃️ Testing Vector Store with New Model")
    print("=" * 60)
    
    try:
        from rag_age.vector_store import diagnose, get_vector_store
        
        # Run diagnostics
        diagnostics = diagnose()
        print("📋 System Diagnostics:")
        for key, value in diagnostics.items():
            status = "✅" if value else "❌" if isinstance(value, bool) else "ℹ️"
            print(f"  {status} {key}: {value}")
        
        if not diagnostics.get("GOOGLE_API_KEY_PRESENT"):
            print("❌ API key not present")
            return False
        
        if not diagnostics.get("DATA_DIR_EXISTS"):
            print("❌ Data directory doesn't exist")
            return False
        
        if diagnostics.get("PDF_COUNT", 0) == 0:
            print("❌ No PDF files found")
            return False
        
        print("\n🔄 Attempting to load/build vector store with new embedding model...")
        
        # Try to get the vector store (will rebuild if needed)
        db = get_vector_store(force_rebuild=False)
        
        print("✅ Vector store loaded successfully!")
        
        # Test similarity search
        print("\n🔍 Testing similarity search...")
        results = db.similarity_search("test query", k=1)
        
        if results:
            print(f"✅ Search successful! Found {len(results)} results")
            print(f"📄 First result preview: {results[0].page_content[:100]}...")
            return True
        else:
            print("⚠️ Search returned no results (this might be normal)")
            return True
            
    except Exception as e:
        error_msg = str(e)
        print(f"❌ Vector store test failed: {error_msg}")
        
        if "quota" in error_msg.lower() or "limit" in error_msg.lower():
            print("💡 Still hitting quota limits. The new embedding model may not have different quotas.")
            return False
        
        return False

def test_rag_agent():
    """Test the RAG agent with the new embedding model"""
    print("\n🤖 Testing RAG Agent with New Model")
    print("=" * 60)
    
    try:
        from rag_age.rag_agent import ResearchAgent
        
        print("🔄 Initializing ResearchAgent...")
        agent = ResearchAgent()
        
        print("✅ ResearchAgent initialized successfully!")
        
        print("🔍 Testing query with new embedding model...")
        test_question = "What is artificial intelligence?"
        
        answer = agent.query(test_question)
        
        print(f"✅ Query successful!")
        print(f"❓ Question: {test_question}")
        print(f"💬 Answer: {answer[:200]}...")
        
        return True
        
    except Exception as e:
        error_msg = str(e)
        print(f"❌ RAG agent test failed: {error_msg}")
        
        if "quota" in error_msg.lower() or "limit" in error_msg.lower():
            print("💡 Still hitting quota limits with the new model.")
        
        return False

def main():
    """Main test function"""
    print("🚀 Testing Embedding Model Fix")
    print("Using: models/gemini-embedding-exp")
    print("=" * 60)
    
    results = {
        "embedding_model": False,
        "vector_store": False,
        "rag_agent": False
    }
    
    # Test 1: Direct embedding model
    results["embedding_model"] = test_embedding_model()
    
    # Test 2: Vector store with new model
    if results["embedding_model"]:
        results["vector_store"] = test_vector_store_with_new_model()
    else:
        print("\n⏭️ Skipping vector store test due to embedding failure")
    
    # Test 3: RAG agent
    if results["vector_store"]:
        results["rag_agent"] = test_rag_agent()
    else:
        print("\n⏭️ Skipping RAG agent test due to vector store failure")
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 60)
    
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{status} {test_name.replace('_', ' ').title()}")
    
    if all(results.values()):
        print("\n🎉 ALL TESTS PASSED! The embedding model fix is working!")
        print("\n📝 Next steps:")
        print("   - Restart your RAG and SMOL servers")
        print("   - Test the Streamlit UI")
        print("   - Try asking questions again")
    else:
        print("\n⚠️ Some tests failed. Check the details above.")
        print("\n🔧 Troubleshooting:")
        print("   - Verify API key has sufficient quota")
        print("   - Check if the new embedding model has different limits")
        print("   - Consider waiting 24 hours for quota reset")

if __name__ == "__main__":
    main()