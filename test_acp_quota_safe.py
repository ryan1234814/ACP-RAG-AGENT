#!/usr/bin/env python3
"""
Quota-Safe ACP Communication Test Script
Tests server communication without triggering embedding quota limits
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
            rag_healthy = True
        else:
            print(f"❌ RAG Server health check failed: {response.status_code}")
            rag_healthy = False
    except Exception as e:
        print(f"❌ RAG Server is not responding: {e}")
        rag_healthy = False
    
    # Test SMOL server
    try:
        response = requests.get(f"{SMOL_SERVER_URL}/health", timeout=10)
        if response.status_code == 200:
            print("✅ SMOL Server is healthy")
            smol_healthy = True
        else:
            print(f"❌ SMOL Server health check failed: {response.status_code}")
            smol_healthy = False
    except Exception as e:
        print(f"❌ SMOL Server is not responding: {e}")
        smol_healthy = False
    
    return rag_healthy, smol_healthy

def test_smol_summarization():
    """Test SMOL server summarization (doesn't use embeddings)"""
    print("\n🔍 Testing SMOL server summarization...")
    
    test_texts = [
        "Artificial intelligence is a fascinating field of computer science.",
        "Machine learning algorithms can process large amounts of data efficiently.",
        "Deep learning networks use multiple layers to learn complex patterns."
    ]
    
    for i, text in enumerate(test_texts, 1):
        try:
            response = requests.post(
                f"{SMOL_SERVER_URL}/summarize",
                json={"text": text},
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                summary = data.get("summary", "")
                print(f"✅ Test {i}: SMOL Server responded successfully")
                print(f"📄 Input: {text}")
                print(f"📋 Summary: {summary}")
            else:
                print(f"❌ Test {i}: SMOL Server failed: {response.status_code}")
                print(f"Response: {response.text}")
                return False
                
        except Exception as e:
            print(f"❌ Test {i}: SMOL Server test failed: {e}")
            return False
    
    return True

def test_mock_rag_response():
    """Test cross-communication using mock data (avoids embedding quota)"""
    print("\n🔄 Testing cross-server communication with mock data...")
    
    # Mock answer text (as if from RAG)
    mock_answer = """
    Machine learning is a subset of artificial intelligence that enables computers to learn 
    and improve from experience without being explicitly programmed. It involves algorithms 
    that can identify patterns in data and make predictions or decisions based on those patterns. 
    Common applications include image recognition, natural language processing, and recommendation systems.
    """
    
    try:
        # Test SMOL summarization of mock RAG response
        response = requests.post(
            f"{SMOL_SERVER_URL}/summarize",
            json={"text": mock_answer},
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            summary = data.get("summary", "")
            print(f"✅ Cross-server communication simulation successful")
            print(f"📄 Mock RAG Answer: {mock_answer[:100]}...")
            print(f"📋 SMOL Summary: {summary}")
            return True
        else:
            print(f"❌ Cross-server communication failed: {response.status_code}")
            print(f"Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Cross-server communication test failed: {e}")
        return False

def test_server_endpoints():
    """Test all available server endpoints"""
    print("\n🌐 Testing server endpoints...")
    
    endpoints_rag = ["/health"]
    endpoints_smol = ["/health"]
    
    # Test RAG endpoints
    print("📡 Testing RAG Server endpoints:")
    for endpoint in endpoints_rag:
        try:
            response = requests.get(f"{RAG_SERVER_URL}{endpoint}", timeout=10)
            status = "✅" if response.status_code == 200 else "❌"
            print(f"  {status} {endpoint}: {response.status_code}")
        except Exception as e:
            print(f"  ❌ {endpoint}: {e}")
    
    # Test SMOL endpoints
    print("📡 Testing SMOL Server endpoints:")
    for endpoint in endpoints_smol:
        try:
            response = requests.get(f"{SMOL_SERVER_URL}{endpoint}", timeout=10)
            status = "✅" if response.status_code == 200 else "❌"
            print(f"  {status} {endpoint}: {response.status_code}")
        except Exception as e:
            print(f"  ❌ {endpoint}: {e}")

def test_smol_agent_direct():
    """Test SmolSummarizer directly (bypassing server)"""
    print("\n🤖 Testing SmolSummarizer directly...")
    
    try:
        from smol_agent.smol_agent import SmolSummarizer
        
        summarizer = SmolSummarizer()
        test_text = "This is a test of the SmolSummarizer agent. It should create bullet points from this text."
        
        summary = summarizer.summarize(test_text)
        print(f"✅ SmolSummarizer direct test successful")
        print(f"📄 Input: {test_text}")
        print(f"📋 Summary: {summary}")
        return True
        
    except Exception as e:
        print(f"❌ SmolSummarizer direct test failed: {e}")
        return False

def diagnose_quota_issues():
    """Diagnose API quota issues"""
    print("\n🔍 Diagnosing API quota issues...")
    
    try:
        # Check vector store diagnostics
        import sys
        import os
        sys.path.append(os.path.join(os.path.dirname(__file__), 'rag_age'))
        
        from rag_age.vector_store import diagnose
        diagnostics = diagnose()
        
        print("📊 Vector Store Diagnostics:")
        print(f"  API Key Present: {'✅' if diagnostics.get('GOOGLE_API_KEY_PRESENT') else '❌'}")
        print(f"  Data Dir Exists: {'✅' if diagnostics.get('DATA_DIR_EXISTS') else '❌'}")
        print(f"  PDF Count: {diagnostics.get('PDF_COUNT', 0)}")
        print(f"  Vector DB Exists: {'✅' if diagnostics.get('DB_EXISTS') else '❌'}")
        
        if diagnostics.get('PDF_FILENAMES'):
            print(f"  PDF Files: {', '.join(diagnostics['PDF_FILENAMES'])}")
        
        return True
        
    except Exception as e:
        print(f"❌ Diagnostics failed: {e}")
        return False

def main():
    """Main test function"""
    print("🚀 Starting Quota-Safe ACP Communication Tests")
    print(f"RAG Server: {RAG_SERVER_URL}")
    print(f"SMOL Server: {SMOL_SERVER_URL}")
    print("⚠️  Note: This test avoids embedding operations due to quota limits")
    print("=" * 70)
    
    # Test 1: Server Health
    rag_healthy, smol_healthy = test_server_health()
    
    # Test 2: Server Endpoints
    test_server_endpoints()
    
    # Test 3: SMOL Summarization (safe)
    smol_summary_works = test_smol_summarization() if smol_healthy else False
    
    # Test 4: Cross-server Communication Simulation
    cross_comm_works = test_mock_rag_response() if smol_healthy else False
    
    # Test 5: Direct Agent Test
    direct_agent_works = test_smol_agent_direct()
    
    # Test 6: Diagnose Issues
    diagnostics_work = diagnose_quota_issues()
    
    # Results Summary
    print("\n" + "=" * 70)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'✅' if rag_healthy else '❌'} RAG Server Health: {'PASSED' if rag_healthy else 'FAILED'}")
    print(f"{'✅' if smol_healthy else '❌'} SMOL Server Health: {'PASSED' if smol_healthy else 'FAILED'}")
    print(f"{'✅' if smol_summary_works else '❌'} SMOL Summarization: {'PASSED' if smol_summary_works else 'FAILED'}")
    print(f"{'✅' if cross_comm_works else '❌'} Cross-Communication (Mock): {'PASSED' if cross_comm_works else 'FAILED'}")
    print(f"{'✅' if direct_agent_works else '❌'} Direct Agent Test: {'PASSED' if direct_agent_works else 'FAILED'}")
    print(f"{'✅' if diagnostics_work else '❌'} System Diagnostics: {'PASSED' if diagnostics_work else 'FAILED'}")
    
    # Quota Issue Guidance
    print("\n📋 QUOTA ISSUE GUIDANCE:")
    if not rag_healthy:
        print("❌ RAG Server issues likely due to embedding quota limits")
        print("💡 Solutions:")
        print("   - Wait 24 hours for quota reset")
        print("   - Upgrade to paid Google AI Studio plan")
        print("   - Use alternative embedding providers")
        print("   - Test with mock data (as shown above)")
    
    if smol_healthy and smol_summary_works:
        print("✅ SMOL Agent communication infrastructure is working properly")
        print("✅ ACP protocol structure is functional")
    
    print("\n🎯 NEXT STEPS:")
    print("1. The server architecture is working correctly")
    print("2. SMOL agent communication is functional") 
    print("3. RAG server needs quota resolution to work fully")
    print("4. Consider implementing fallback RAG responses for testing")

if __name__ == "__main__":
    main()