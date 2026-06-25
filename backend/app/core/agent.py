
from crewai import Agent, Task, Crew, Process
import os
from dotenv import load_dotenv
from .vector_store import get_vector_store

class ResearchAgent:
    def __init__(self):
        load_dotenv()
        groq_api_key = os.getenv("GROQ_API_KEY", "")
        if groq_api_key:
            os.environ["GROQ_API_KEY"] = groq_api_key
        
        self.vector_store = None
        try:
            self.vector_store = get_vector_store()
        except Exception as e:
            print(f"Vector store not ready yet: {e}")

        # Use Groq Llama 3.3 70b
        self.research_agent = Agent(
            role="Research Assistant",
            goal="Answer research questions precisely using context from academic papers.",
            backstory="You are an expert academic researcher. You analyze provided context from research papers to answer questions accurately and concisely.",
            verbose=True,
            allow_delegation=False,
            llm="groq/llama-3.3-70b-versatile"
        )

    def refresh_vector_store(self):
        """Force rebuild the vector store from PDFs in DATA_DIR."""
        self.vector_store = get_vector_store(force_rebuild=True)

    def query(self, question: str):
        if not os.getenv("GROQ_API_KEY"):
            raise EnvironmentError("GROQ_API_KEY is not set.")
        
        if not self.vector_store:
            try:
                self.vector_store = get_vector_store()
            except Exception as e:
                print(f"Error loading vector store: {e}")
            
        if not self.vector_store:
            raise RuntimeError("No research papers found. Please upload at least one PDF file first.")
            
        docs = self.vector_store.similarity_search(question, k=3)
        context = "\n".join([d.page_content for d in docs])

        research_task = Task(
            description=f"Analyze the following context and answer the question.\n\nContext:\n{context}\n\nQuestion: {question}",
            expected_output="A concise and accurate answer based on the provided context.",
            agent=self.research_agent
        )

        crew = Crew(
            agents=[self.research_agent],
            tasks=[research_task],
            process=Process.sequential
        )

        result = crew.kickoff()
        return str(result)

class SmolSummarizer:
    def __init__(self):
        load_dotenv()
        groq_api_key = os.getenv("GROQ_API_KEY", "")
        if groq_api_key:
            os.environ["GROQ_API_KEY"] = groq_api_key
        
        self.summarizer_agent = Agent(
            role="Summarizer",
            goal="Summarize long answers into 3 concise bullet points.",
            backstory="You are a summary expert who can distill complex information into brief, actionable points.",
            verbose=True,
            allow_delegation=False,
            llm="groq/llama-3.3-70b-versatile"
        )
        
    def summarize(self, text: str):
        summary_task = Task(
            description=f"Summarize the following text in exactly 3 concise bullet points.\n\nText:\n{text}",
            expected_output="3 bullet points summarizing the main findings.",
            agent=self.summarizer_agent
        )

        crew = Crew(
            agents=[self.summarizer_agent],
            tasks=[summary_task],
            process=Process.sequential
        )

        result = crew.kickoff()
        return str(result)
