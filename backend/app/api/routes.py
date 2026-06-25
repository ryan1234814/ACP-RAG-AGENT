from fastapi import APIRouter, Body, HTTPException, UploadFile, File
from ..core.agent import ResearchAgent, SmolSummarizer
from ..core.vector_store import DATA_DIR
import os
import shutil
import asyncio

router = APIRouter()
rag_agent = ResearchAgent()
summarizer = SmolSummarizer()

@router.get("/health")
def health():
    return {"status": "ok"}

@router.get("/ask")
async def ask(q: str):
    try:
        # Run synchronous CrewAI in a separate thread to avoid blocking the event loop
        answer = await asyncio.to_thread(rag_agent.query, q)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/summarize")
async def summarize(text: str = Body(..., embed=True)):
    try:
        summary = await asyncio.to_thread(summarizer.summarize, text)
        return {"summary": summary}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/ask_summarized")
async def ask_summarized(q: str):
    try:
        # Run both tasks in threads
        answer = await asyncio.to_thread(rag_agent.query, q)
        summary = await asyncio.to_thread(summarizer.summarize, answer)
        return {
            "question": q,
            "answer": answer,
            "summary": summary
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    file_path = os.path.join(DATA_DIR, file.filename)
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Rebuild vector store in thread
        await asyncio.to_thread(rag_agent.refresh_vector_store)
        
        return {"message": f"Successfully uploaded {file.filename}", "filename": file.filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/papers")
def list_papers():
    if not os.path.exists(DATA_DIR):
        return {"papers": []}
    papers = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    return {"papers": papers}

@router.post("/rebuild")
async def rebuild_index():
    try:
        await asyncio.to_thread(rag_agent.refresh_vector_store)
        return {"message": "Vector store rebuilt successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
