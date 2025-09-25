#!/usr/bin/env python3
"""
Test different embedding models to find one that works
"""

import os
from dotenv import load_dotenv
import google.generativeai as genai

def test_available_models():
    """Test which embedding models are available and working"""
    
    # Load environment variables
    load_dotenv()
    load_dotenv(os.path.join(os.path.dirname(__file__), 'rag_age', '.env'))
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ GOOGLE_API_KEY not found")
        return
    
    genai.configure(api_key=api_key)
    
    print("🔍 Available Models:")
    print("=" * 50)
    
    # List all models
    for model in genai.list_models():
        if 'embedding' in model.name.lower():
            print(f"📊 {model.name}")
            print(f"   Supported methods: {model.supported_generation_methods}")
    
    print("\n🧪 Testing Embedding Models:")
    print("=" * 50)
    
    # Test different embedding models
    embedding_models = [
        "models/embedding-001",
        "models/text-embedding-004", 
        "models/gemini-embedding-exp-03-07",
        "models/gemini-embedding-exp",
        "models/gemini-embedding-001"
    ]
    
    test_text = "This is a test embedding."
    
    for model_name in embedding_models:
        print(f"\n🔬 Testing {model_name}...")
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            
            embeddings = GoogleGenerativeAIEmbeddings(
                model=model_name, 
                google_api_key=api_key
            )
            
            # Test embedding
            vector = embeddings.embed_query(test_text)
            print(f"✅ SUCCESS - Dimension: {len(vector)}")
            
            return model_name  # Return the first working model
            
        except Exception as e:
            error_msg = str(e)
            if "404" in error_msg:
                print(f"❌ Model not found")
            elif "quota" in error_msg.lower() or "limit" in error_msg.lower():
                print(f"❌ Quota exceeded")
            elif "500" in error_msg:
                print(f"❌ Internal server error")
            else:
                print(f"❌ Error: {error_msg[:100]}...")
    
    print("\n💡 No working embedding models found. This suggests:")
    print("   - All embedding models are hitting quota limits")
    print("   - API key may need different permissions")
    print("   - Wait 24 hours for quota reset")
    
    return None

if __name__ == "__main__":
    working_model = test_available_models()
    if working_model:
        print(f"\n🎉 Found working model: {working_model}")
    else:
        print("\n😞 No working embedding models found")