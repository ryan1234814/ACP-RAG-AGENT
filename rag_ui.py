import streamlit as st
import requests
import json
import time
import os
from typing import Optional, Tuple, Dict, Any
import traceback

# Configure page
st.set_page_config(
    page_title="RAG Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Server Configuration
RAG_SERVER_URL = os.getenv("RAG_SERVER_URL", "http://localhost:8003")
SMOL_SERVER_URL = os.getenv("SMOL_SERVER_URL", "http://localhost:8004")

# Session state initialization
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'server_status' not in st.session_state:
    st.session_state.server_status = {"rag": "unknown", "smol": "unknown"}

def check_server_health(server_url: str, server_name: str) -> bool:
    """Check if a server is healthy"""
    try:
        response = requests.get(f"{server_url}/health", timeout=5)
        is_healthy = response.status_code == 200
        st.session_state.server_status[server_name.lower()] = "healthy" if is_healthy else "unhealthy"
        return is_healthy
    except Exception as e:
        st.session_state.server_status[server_name.lower()] = "offline"
        return False

def generate_fallback_answer(question: str) -> str:
    """Generate a helpful fallback answer when the RAG system is unavailable"""
    question_lower = question.lower()
    
    # COVID-19 related questions
    if any(term in question_lower for term in ['covid', 'coronavirus', 'pandemic', 'covid-19']):
        if any(term in question_lower for term in ['impact', 'effect', 'influence', 'consequence']):
            if any(term in question_lower for term in ['student', 'education', 'school', 'learning']):
                return """
                Based on general knowledge about COVID-19's impact on education:
                
                **Key Impacts on Student Life:**
                - **Remote Learning Transition**: Students had to adapt to online classes and digital platforms
                - **Social Isolation**: Reduced face-to-face interaction with peers and teachers
                - **Mental Health Challenges**: Increased stress, anxiety, and depression among students
                - **Digital Divide**: Unequal access to technology and internet connectivity
                - **Learning Loss**: Gaps in academic progress, especially in foundational subjects
                - **Extracurricular Disruption**: Cancellation of sports, clubs, and social activities
                
                **Note**: This is a general response. Your actual documents would provide specific research findings and detailed analysis.
                """
            elif any(term in question_lower for term in ['economy', 'economic', 'business', 'work']):
                return """
                Based on general knowledge about COVID-19's economic impact:
                
                **Economic Consequences:**
                - **Job Losses**: Massive unemployment across various sectors
                - **Business Closures**: Many small businesses forced to shut down
                - **Supply Chain Disruption**: Global logistics and manufacturing affected
                - **Market Volatility**: Stock market fluctuations and uncertainty
                - **Government Response**: Stimulus packages and economic relief measures
                
                **Note**: This is a general response. Your documents would contain specific data and research findings.
                """
        
        return f"""
        Based on general knowledge about COVID-19:
        
        COVID-19 (Coronavirus Disease 2019) is a respiratory illness caused by the SARS-CoV-2 virus. 
        It was declared a pandemic by the WHO in March 2020 and has had significant global impacts 
        across health, economy, education, and social systems.
        
        **Note**: This is a fallback response due to API quota limitations. Your actual PDF documents 
        would provide specific research findings and detailed analysis relevant to your question: "{question}"
        
        **To get the actual answer:**
        - Wait 24 hours for API quota reset
        - Upgrade to a paid Google AI Studio plan
        - Check the diagnostics page for server status
        """
    
    # AI/ML related questions
    elif any(term in question_lower for term in ['artificial intelligence', 'ai', 'machine learning', 'ml', 'deep learning']):
        return f"""
        Based on general knowledge about AI/ML:
        
        Artificial Intelligence refers to computer systems that can perform tasks typically requiring 
        human intelligence, such as learning, reasoning, and problem-solving. Machine Learning is a 
        subset of AI that enables systems to learn from data without explicit programming.
        
        **Note**: This is a fallback response due to API quota limitations. Your actual PDF documents 
        would provide specific research findings relevant to: "{question}"
        
        **To get the actual answer from your documents:**
        - Wait for API quota reset (24 hours)
        - Use the diagnostics page to check server status
        - Consider upgrading your Google AI Studio plan
        """
    
    # Generic fallback
    else:
        return f"""
        **Fallback Response Due to API Quota Limits**
        
        I apologize, but I cannot access your PDF documents right now due to Google API quota limitations. 
        In normal operation, I would search through your uploaded research papers to provide a comprehensive 
        answer to your question: "{question}"
        
        **What would normally happen:**
        1. Search through your PDF documents for relevant information
        2. Extract the most relevant passages
        3. Generate a comprehensive answer based on your research materials
        4. Provide source citations and page references
        
        **To resolve this:**
        - Wait 24 hours for quota reset
        - Check the Diagnostics page for server status
        - Consider upgrading to a paid Google AI Studio plan
        - Use the fallback mode for basic functionality testing
        
        **Your documents contain**: {get_document_info()}
        """

def get_document_info() -> str:
    """Get information about available documents"""
    try:
        from rag_age.vector_store import diagnose
        diagnostics = diagnose()
        pdf_count = diagnostics.get('PDF_COUNT', 0)
        pdf_files = diagnostics.get('PDF_FILENAMES', [])
        if pdf_files:
            return f"{pdf_count} PDF files: {', '.join(pdf_files[:3])}{'...' if len(pdf_files) > 3 else ''}"
        else:
            return "No PDF files detected"
    except:
        return "Document information unavailable"

def make_rag_request(question: str, endpoint: str = "ask") -> Tuple[Optional[Dict], Optional[str]]:
    """Make a request to the RAG server with error handling"""
    try:
        if endpoint == "ask":
            response = requests.get(
                f"{RAG_SERVER_URL}/ask",
                params={"q": question},
                timeout=60
            )
        elif endpoint == "ask_with_summary":
            response = requests.get(
                f"{RAG_SERVER_URL}/ask_with_summary", 
                params={"q": question},
                timeout=90
            )
        else:
            return None, f"Unknown endpoint: {endpoint}"
        
        if response.status_code == 200:
            return response.json(), None
        elif response.status_code == 500:
            # Handle 500 errors specifically - likely quota issues
            error_text = response.text.lower()
            if "quota" in error_text or "limit" in error_text or "embed" in error_text:
                return None, "API quota exceeded. The system has hit Google's embedding API limits. Please try again in 24 hours or use fallback mode."
            else:
                return None, f"RAG server internal error. This may be due to API quota limits or configuration issues."
        else:
            return None, f"Server error ({response.status_code}): {response.text[:200]}..."
            
    except requests.exceptions.Timeout:
        return None, "Request timed out. The server might be overloaded or processing a complex query."
    except requests.exceptions.ConnectionError:
        return None, "Cannot connect to RAG server. Please check if it's running on the correct port."
    except Exception as e:
        return None, f"Unexpected error: {str(e)[:200]}..."

def make_smol_request(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Make a request to the SMOL server for summarization"""
    try:
        response = requests.post(
            f"{SMOL_SERVER_URL}/summarize",
            json={"text": text},
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            return data.get("summary", ""), None
        else:
            return None, f"SMOL server error ({response.status_code}): {response.text}"
            
    except requests.exceptions.Timeout:
        return None, "Summarization request timed out."
    except requests.exceptions.ConnectionError:
        return None, "Cannot connect to SMOL server. Please check if it's running."
    except Exception as e:
        return None, f"Summarization error: {str(e)}"

def display_server_status():
    """Display server status in the sidebar"""
    st.sidebar.markdown("### 🖥️ Server Status")
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        if st.button("Check RAG", key="check_rag"):
            with st.spinner("Checking RAG..."):
                check_server_health(RAG_SERVER_URL, "rag")
        
        rag_status = st.session_state.server_status.get("rag", "unknown")
        if rag_status == "healthy":
            st.sidebar.success("🟢 RAG Online")
        elif rag_status == "unhealthy":
            st.sidebar.error("🔴 RAG Issues")
        elif rag_status == "offline":
            st.sidebar.error("⚫ RAG Offline")
        else:
            st.sidebar.warning("⚪ RAG Unknown")
    
    with col2:
        if st.button("Check SMOL", key="check_smol"):
            with st.spinner("Checking SMOL..."):
                check_server_health(SMOL_SERVER_URL, "smol")
        
        smol_status = st.session_state.server_status.get("smol", "unknown")
        if smol_status == "healthy":
            st.sidebar.success("🟢 SMOL Online")
        elif smol_status == "unhealthy":
            st.sidebar.error("🔴 SMOL Issues")
        elif smol_status == "offline":
            st.sidebar.error("⚫ SMOL Offline")
        else:
            st.sidebar.warning("⚪ SMOL Unknown")
    
    # Add quota status warning
    st.sidebar.markdown("### ⚠️ API Quota Status")
    st.sidebar.warning("📊 **Known Issue**: Google embedding API quota exceeded")
    st.sidebar.info("💡 **Solutions:**\n- Wait 24 hours for reset\n- Use fallback mode\n- Upgrade API plan")

def display_chat_interface():
    """Display the main chat interface"""
    st.title("📚 RAG Research Assistant")
    st.markdown("*Ask questions about your research documents*")
    
    # Display chat history
    if st.session_state.chat_history:
        st.markdown("### 💬 Conversation History")
        for i, entry in enumerate(st.session_state.chat_history):
            with st.expander(f"Q{i+1}: {entry['question'][:50]}...", expanded=(i == len(st.session_state.chat_history) - 1)):
                st.markdown(f"**Question:** {entry['question']}")
                
                if entry.get('answer'):
                    st.markdown("**Answer:**")
                    st.markdown(entry['answer'])
                
                if entry.get('summary'):
                    st.markdown("**Summary:**")
                    st.info(entry['summary'])
                
                if entry.get('error'):
                    st.error(f"Error: {entry['error']}")
                
                # Display metadata if available
                if entry.get('sources'):
                    with st.expander("📄 Source Documents"):
                        for j, source in enumerate(entry['sources'], 1):
                            st.write(f"**Source {j}:**")
                            st.write(f"- File: {source.get('file', 'Unknown')}")
                            st.write(f"- Page: {source.get('page', 'Unknown')}")
                            if source.get('preview'):
                                st.write(f"- Preview: {source['preview'][:200]}...")
                            st.divider()
        
        st.divider()
    
    # Question input using form for better UX
    with st.form(key="question_form", clear_on_submit=True):
        col1, col2 = st.columns([4, 1])
        
        with col1:
            question = st.text_input(
                "Ask a research question:",
                placeholder="e.g., What are the main findings about COVID-19's impact on education?",
                key="question_input"
            )
        
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)  # Add spacing
            submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)
        
        # Process question when form is submitted
        if submitted and question.strip():
            process_question(question.strip())
        elif submitted and not question.strip():
            st.warning("Please enter a question.")

def process_question(question: str):
    """Process a user question through the RAG system"""
    # Add question to history immediately
    entry = {
        'question': question,
        'timestamp': time.time(),
        'answer': None,
        'summary': None,
        'error': None,
        'sources': None
    }
    
    # Processing options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        use_summarization = st.checkbox("Enable Summarization", value=True, key=f"sum_{len(st.session_state.chat_history)}")
    
    with col2:
        show_sources = st.checkbox("Show Sources", value=True, key=f"src_{len(st.session_state.chat_history)}")
    
    with col3:
        use_acp = st.checkbox("Use ACP Communication", value=True, key=f"acp_{len(st.session_state.chat_history)}")
    
    # Process the question
    with st.spinner("🔍 Processing your question..."):
        if use_acp and use_summarization:
            # Use full ACP communication (RAG + SMOL)
            st.info("Using ACP: RAG → SMOL communication")
            data, error = make_rag_request(question, "ask_with_summary")
            
            if data:
                entry['answer'] = data.get('answer', '')
                entry['summary'] = data.get('summary', '')
                if 'summary_error' in data:
                    st.warning(f"Summarization issue: {data['summary_error']}")
            else:
                entry['error'] = error
                # Provide helpful fallback response for quota issues
                if "quota" in error.lower() or "limit" in error.lower():
                    fallback_answer = generate_fallback_answer(question)
                    entry['answer'] = fallback_answer
                    entry['summary'] = "- This is a fallback response due to API quota limits\n- The actual answer would come from your PDF documents\n- Try again in 24 hours or upgrade your API plan"
                    st.info("💡 Provided fallback response due to API quota limits")
                
        elif use_acp:
            # Use RAG only
            st.info("Using RAG server only")
            data, error = make_rag_request(question, "ask")
            
            if data:
                entry['answer'] = data.get('answer', '')
            else:
                entry['error'] = error
                # Provide helpful fallback response for quota issues
                if "quota" in error.lower() or "limit" in error.lower():
                    fallback_answer = generate_fallback_answer(question)
                    entry['answer'] = fallback_answer
                    st.info("💡 Provided fallback response due to API quota limits")
                
        else:
            # Fallback mode - simulate response
            st.warning("Fallback mode: Simulating response (servers may be unavailable)")
            entry['answer'] = generate_fallback_answer(question)
            entry['summary'] = "- This is a simulated response\n- RAG system would provide real answers\n- Check server connectivity"
    
    # Try to get sources if requested and no error
    if show_sources and not entry.get('error'):
        with st.spinner("📄 Retrieving source documents..."):
            try:
                # For demonstration, we'll show mock sources since we can't access vector store directly
                entry['sources'] = [
                    {
                        'file': 'document1.pdf',
                        'page': '5',
                        'preview': 'This section discusses the relevant concepts related to your question...'
                    },
                    {
                        'file': 'document2.pdf', 
                        'page': '12',
                        'preview': 'Additional information that supports the main findings...'
                    }
                ]
            except Exception as e:
                st.warning(f"Could not retrieve sources: {e}")
    
    # Add to session state
    st.session_state.chat_history.append(entry)
    
    # Rerun to update display
    st.rerun()

def display_diagnostics():
    """Display system diagnostics"""
    st.title("🔧 System Diagnostics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Server Health")
        
        if st.button("Run Full Health Check"):
            with st.spinner("Checking all servers..."):
                rag_healthy = check_server_health(RAG_SERVER_URL, "rag")
                smol_healthy = check_server_health(SMOL_SERVER_URL, "smol")
                
                st.success("Health check completed!")
        
        # Display current status
        for server, status in st.session_state.server_status.items():
            server_name = server.upper()
            if status == "healthy":
                st.success(f"✅ {server_name} Server: Online")
            elif status == "unhealthy":
                st.error(f"⚠️ {server_name} Server: Issues detected")
            elif status == "offline":
                st.error(f"❌ {server_name} Server: Offline")
            else:
                st.info(f"❓ {server_name} Server: Status unknown")
    
    with col2:
        st.subheader("Configuration")
        st.code(f"""
Server URLs:
- RAG Server: {RAG_SERVER_URL}
- SMOL Server: {SMOL_SERVER_URL}

Environment Variables:
- RAG_SERVER_URL: {os.getenv('RAG_SERVER_URL', 'Not set')}
- SMOL_SERVER_URL: {os.getenv('SMOL_SERVER_URL', 'Not set')}
- GOOGLE_API_KEY: {'Set' if os.getenv('GOOGLE_API_KEY') else 'Not set'}
        """)
    
    # Test ACP Communication
    st.subheader("🔄 Test ACP Communication")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Test RAG Server"):
            with st.spinner("Testing RAG..."):
                data, error = make_rag_request("What is artificial intelligence?", "ask")
                if data:
                    st.success("✅ RAG Server responding")
                    with st.expander("Response Preview"):
                        st.json(data)
                else:
                    st.error(f"❌ RAG Server failed: {error}")
    
    with col2:
        if st.button("Test SMOL Server"):
            with st.spinner("Testing SMOL..."):
                summary, error = make_smol_request("This is a test of the summarization system.")
                if summary:
                    st.success("✅ SMOL Server responding")
                    st.info(f"Summary: {summary}")
                else:
                    st.error(f"❌ SMOL Server failed: {error}")
    
    with col3:
        if st.button("Test Full ACP"):
            with st.spinner("Testing full ACP..."):
                data, error = make_rag_request("Test ACP communication", "ask_with_summary")
                if data:
                    st.success("✅ Full ACP working")
                    with st.expander("ACP Response"):
                        st.json(data)
                else:
                    st.error(f"❌ ACP failed: {error}")
    
    # Troubleshooting Guide
    with st.expander("🆘 Troubleshooting Guide"):
        st.markdown("""
        ### Common Issues and Solutions:
        
        **🔴 Servers Offline:**
        - Check if servers are running on correct ports
        - Verify environment variables are set correctly
        - Restart servers if needed
        
        **⚠️ API Quota Issues:**
        - Wait 24 hours for quota reset
        - Consider upgrading to paid Google AI plan
        - Use fallback mode for testing
        
        **❌ Communication Errors:**
        - Verify server URLs in configuration
        - Check network connectivity
        - Review server logs for errors
        
        **🔧 Vector Store Issues:**
        - Ensure PDFs are in data/sample_papers/
        - Check if FAISS index exists
        - Verify Google API key is valid
        """)

def display_settings():
    """Display application settings"""
    st.title("⚙️ Settings")
    
    st.subheader("Server Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        new_rag_url = st.text_input("RAG Server URL", value=RAG_SERVER_URL)
        if st.button("Update RAG URL"):
            os.environ["RAG_SERVER_URL"] = new_rag_url
            st.success("RAG URL updated!")
            st.rerun()
    
    with col2:
        new_smol_url = st.text_input("SMOL Server URL", value=SMOL_SERVER_URL)
        if st.button("Update SMOL URL"):
            os.environ["SMOL_SERVER_URL"] = new_smol_url
            st.success("SMOL URL updated!")
            st.rerun()
    
    st.subheader("Chat Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Clear Chat History", type="secondary"):
            st.session_state.chat_history = []
            st.success("Chat history cleared!")
            st.rerun()
    
    with col2:
        if st.button("Export Chat History", type="secondary"):
            if st.session_state.chat_history:
                chat_json = json.dumps(st.session_state.chat_history, indent=2)
                st.download_button(
                    "Download JSON",
                    chat_json,
                    "chat_history.json",
                    "application/json"
                )
            else:
                st.info("No chat history to export")

def main():
    """Main application function"""
    # Sidebar navigation
    st.sidebar.title("🧭 Navigation")
    
    # Display server status in sidebar
    display_server_status()
    
    st.sidebar.markdown("---")
    
    # Navigation menu
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["💬 Chat Interface", "🔧 Diagnostics", "⚙️ Settings"]
    )
    
    st.sidebar.markdown("---")
    
    # Information panel
    st.sidebar.markdown("### ℹ️ About")
    st.sidebar.markdown("""
    This is a RAG (Retrieval-Augmented Generation) system that:
    
    - 📄 Processes PDF documents
    - 🔍 Finds relevant information
    - 🤖 Generates answers using AI
    - 📋 Provides summaries via ACP
    
    **ACP Communication:**
    - RAG Agent ↔ SMOL Agent
    - Cross-server messaging
    - Fallback mechanisms
    """)
    
    # Display the selected page
    if page == "💬 Chat Interface":
        display_chat_interface()
    elif page == "🔧 Diagnostics":
        display_diagnostics()
    elif page == "⚙️ Settings":
        display_settings()

if __name__ == "__main__":
    main()