import google.generativeai as genai
from crewai import Agent
import os
from dotenv import load_dotenv

try:
     # When imported as a package: from rag_age.rag_agent import ResearchAgent
    from .vector_store import get_vector_store
except ImportError:
     # When running this file directly: python rag_age/rag_agent.py
    from vector_store import get_vector_store

class ResearchAgent:
    def __init__(self):
        # Load env from likely locations
        load_dotenv()  # current working directory (e.g., project root)
        _pkg_env = os.path.join(os.path.dirname(__file__), ".env")
        _root_env = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
        for _candidate in (_pkg_env, _root_env):
            if os.path.exists(_candidate):
                load_dotenv(_candidate, override=False)
        api_key = os.getenv("GOOGLE_API_KEY", "")
        if api_key:
            genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-1.5-flash")
        self.vector_store = get_vector_store()
        self.agent=Agent(
            role="Research Assistant",
            goal="Answer research questions using uploaded academic papers",
            backstory="You are a research assistant. Your task is to answer research questions using uploaded academic papers. You have access to a vector store containing academic papers.",

        )
    def query(self, question: str):
        api_key = os.getenv("GOOGLE_API_KEY", "")
        if not api_key:
            raise EnvironmentError("GOOGLE_API_KEY is not set. Please set it before querying.")
        
        docs = self.vector_store.similarity_search(question, k=3)
        context = "\n".join([d.page_content for d in docs])

        
        prompt = f"""
        You are a helpful research assistant.
        Context from papers:
        {context}

        Question: {question}
        Answer concisely and clearly:
        """

        
        response = self.model.generate_content(prompt)
        return response.text