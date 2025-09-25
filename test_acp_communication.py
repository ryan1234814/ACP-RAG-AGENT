#!/usr/bin/env python3
"""
Test script for ACP (Agent Communication Protocol) between RAG and SMOL servers
"""
import requests
import json
import time
import os

# Server URLs
RAG_SERVER_URL = "http://localhost:8003"
SMOL_SERVER_URL = "http://localhost:8004"

def test_server_health():
    """Test if both servers are responding"""
    print("🔧 Testing server health...")
    
    # Test RAG server
    try:
        response = requests.get(f"{RAG_SERVER_URL}/health", timeout=10)
        if response.status_code == 200:
            print("✅ RAG Server is healthy")
        else:
            print(f"❌ RAG Server health check failed: {response.status_code}")
    except Exception as e:
        print(f"❌ RAG Server is not responding: {e}")
        return False
    
    # Test SMOL server
    try:
        response = requests.get(f"{SMOL_SERVER_URL}/health", timeout=10)
        if response.status_code == 200:
            print("✅ SMOL Server is healthy")
        else:
            print(f"❌ SMOL Server health check failed: {response.status_code}")
    except Exception as e:
        print(f"❌ SMOL Server is not responding: {e}")
        return False
    
    return True

def test_rag_direct():
    """Test RAG server directly"""
    print("\n📚 Testing RAG server directly...")
    
    question = "What is artificial intelligence?"
    
    try:
        response = requests.get(
            f"{RAG_SERVER_URL}/ask",
            params={"q": question},
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            answer = data.get("answer", "")
            print(f"✅ RAG Server responded successfully")
            print(f"📝 Question: {question}")
            print(f"💡 Answer: {answer[:200]}..." if len(answer) > 200 else f"💡 Answer: {answer}")
            return answer
        else:
            print(f"❌ RAG Server failed: {response.status_code}")
            print(f"Response: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ RAG Server test failed: {e}")
        return None

def test_smol_direct():
    """Test SMOL server directly"""
    print("\n🔍 Testing SMOL server directly...")
    
    test_text = """
    Artificial intelligence (AI) is a branch of computer science that aims to create machines 
    capable of performing tasks that typically require human intelligence. These tasks include 
    learning, reasoning, problem-solving, perception, and language understanding. AI systems 
    can be categorized into narrow AI, which is designed for specific tasks, and general AI, 
    which would have human-like cognitive abilities across all domains.
    """
    
    try:
        response = requests.post(
            f"{SMOL_SERVER_URL}/summarize",
            json={"text": test_text},
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            summary = data.get("summary", "")
            print(f"✅ SMOL Server responded successfully")
            print(f"📄 Original text: {test_text[:100]}...")
            print(f"📋 Summary: {summary}")
            return summary
        else:
            print(f"❌ SMOL Server failed: {response.status_code}")
            print(f"Response: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ SMOL Server test failed: {e}")
        return None

def test_cross_server_communication():
    """Test communication between RAG and SMOL servers"""
    print("\n🔄 Testing cross-server communication...")
    
    question = "What are the benefits of machine learning?"
    
    try:
        # Test RAG server with summarization (should call SMOL server)
        response = requests.get(
            f"{RAG_SERVER_URL}/ask_with_summary",
            params={"q": question},
            timeout=60
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Cross-server communication successful")
            print(f"📝 Question: {data.get('question', 'N/A')}")
            
            answer = data.get('answer', '')
            if answer:
                print(f"💡 Full Answer: {answer[:150]}..." if len(answer) > 150 else f"💡 Full Answer: {answer}")
            
            summary = data.get('summary', '')
            if summary:
                print(f"📋 Summary: {summary}")
            
            if 'summary_error' in data:
                print(f"⚠️  Summary Error: {data['summary_error']}")
            
            return True
        else:
            print(f"❌ Cross-server communication failed: {response.status_code}")
            print(f"Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Cross-server communication test failed: {e}")
        return False

def test_smol_ask_summarized():
    """Test SMOL server asking RAG server"""
    print("\n🔄 Testing SMOL -> RAG communication...")
    
    question = "What is deep learning?"
    
    try:
        # Update the RAG server URL for SMOL to use
        os.environ["RAG_SERVER_URL"] = RAG_SERVER_URL
        
        response = requests.get(
            f"{SMOL_SERVER_URL}/ask_summarized",
            params={"q": question},
            timeout=60
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ SMOL -> RAG communication successful")
            print(f"💡 Response: {json.dumps(data, indent=2)}")
            return True
        else:
            print(f"❌ SMOL -> RAG communication failed: {response.status_code}")
            print(f"Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ SMOL -> RAG communication test failed: {e}")
        return False

def main():
    """Main test function"""
    print("🚀 Starting ACP Communication Tests")
    print(f"RAG Server: {RAG_SERVER_URL}")
    print(f"SMOL Server: {SMOL_SERVER_URL}")
    print("=" * 60)
    
    # Test 1: Server Health
    if not test_server_health():
        print("\n❌ Server health checks failed. Please ensure both servers are running.")
        return
    
    # Test 2: RAG Server Direct
    rag_answer = test_rag_direct()
    if not rag_answer:
        print("\n⚠️  RAG server test failed, but continuing with other tests...")
    
    # Test 3: SMOL Server Direct
    smol_summary = test_smol_direct()
    if not smol_summary:
        print("\n⚠️  SMOL server test failed, but continuing with other tests...")
    
    # Test 4: Cross-server Communication (RAG -> SMOL)
    cross_comm_success = test_cross_server_communication()
    
    # Test 5: SMOL -> RAG Communication
    smol_rag_success = test_smol_ask_summarized()
    
    # Results Summary
    print("\n" + "=" * 60)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 60)
    print(f"✅ Server Health: PASSED")
    print(f"{'✅' if rag_answer else '❌'} RAG Direct: {'PASSED' if rag_answer else 'FAILED'}")
    print(f"{'✅' if smol_summary else '❌'} SMOL Direct: {'PASSED' if smol_summary else 'FAILED'}")
    print(f"{'✅' if cross_comm_success else '❌'} RAG -> SMOL Communication: {'PASSED' if cross_comm_success else 'FAILED'}")
    print(f"{'✅' if smol_rag_success else '❌'} SMOL -> RAG Communication: {'PASSED' if smol_rag_success else 'FAILED'}")
    
    if all([rag_answer, smol_summary, cross_comm_success, smol_rag_success]):
        print("\n🎉 ALL TESTS PASSED! ACP communication is working properly.")
    else:
        print("\n⚠️  Some tests failed. Check the details above.")

if __name__ == "__main__":
    main()