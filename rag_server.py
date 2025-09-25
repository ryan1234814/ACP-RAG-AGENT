from fastapi import FastAPI
from rag_age.rag_agent import ResearchAgent
import os
import httpx


app = FastAPI()
rag_agent = ResearchAgent()
SMOL_SERVER_URL = os.getenv("SMOL_SERVER_URL", "http://localhost:8001")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/ask")
def question(q: str):
    answer = rag_agent.query(q)
    return {"answer": answer}

@app.get("/ask_with_summary")
def question_with_summary(q: str):
    """Answer a question using the RAG agent and summarize the answer via the Smol server."""
    answer = rag_agent.query(q)
    try:
        resp = httpx.post(f"{SMOL_SERVER_URL}/summarize", json={"text": answer}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        summary = data.get("summary", "")
    except Exception as e:
        return {"question": q, "answer": answer, "summary_error": f"Failed to summarize: {e}"}

    return {"question": q, "answer": answer, "summary": summary}