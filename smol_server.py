from fastapi import FastAPI,Body
from smol_agent.smol_agent import SmolSummarizer
import os
import httpx
app = FastAPI()

smol_summarizer = SmolSummarizer()
RAG_SEVER_URL=os.getenv("RAG_SERVER_URL","http://localhost:8000")
@app.post("/summarize")
def summarize(text: str = Body(...,embed=True)):
    summary = smol_summarizer.summarize(text)
    return {"summary": summary}
@app.get("/ask_summarized")
def ask_summarized(q:str):
    try:
        resp=httpx.get(f"{RAG_SEVER_URL}/ask",params={"q":q},timeout=30)
        resp.raise_for_status()
        data=resp.json()    
        answer=data.get("answer","")
    except httpx.RequestException as e:
        return {"error": str(e)}
    return data    
@app.get("/health")
def health():
    return {"status": "ok"}
    
