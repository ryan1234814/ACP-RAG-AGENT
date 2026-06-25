# ACP-RAG Agent

A professional Research Assistant platform using RAG (Retrieval-Augmented Generation) with Llama 3.3 (via Groq) and a React frontend. This project utilizes the **CrewAI** framework for multi-agent orchestration and local **HuggingFace Embeddings** (`all-MiniLM-L6-v2`) for free, offline vector indexing on CPU.

## Project Structure

```
ACP-RAG-AGENT/
├── backend/                # Python FastAPI Backend
│   ├── app/
│   │   ├── api/           # API Routes
│   │   └── core/          # Core Logic (RAG Agent, Summarizer)
│   ├── main.py            # Backend Entry Point
│   ├── .env               # Environment Variables (API Keys)
│   ├── requirements.txt   # Python Dependencies
│   └── venv/              # Python Virtual Environment
├── frontend/               # React (Vite) Frontend
│   ├── src/               # React Components & Styles
│   └── package.json       # JS Dependencies
├── data/                   # Data Storage
│   ├── sample_papers/     # Uploaded PDF Papers
│   └── faiss_index/       # FAISS Vector Store Index
└── README.md
```

## Setup Instructions

### 1. Prerequisites
- **Python 3.11** (Required for CrewAI compatibility)
- Node.js 18+
- Groq API Key

### 2. Backend Setup
1. Navigate to the backend directory:
   ```bash
   cd backend
   ```
2. Create and activate a virtual environment:
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install sentence-transformers langchain-groq litellm
   ```
4. Configure your `.env` file:
   Create a `.env` file in the `backend/` directory and add your Groq API Key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
5. Run the backend server:
   ```bash
   python main.py
   ```
   The API will be available at `http://localhost:8000`.

### 3. Frontend Setup
1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Run the development server:
   ```bash
   npm run dev
   ```
   The UI will be available at `http://localhost:5173`.

## How to Use
1. **Upload Papers**: Use the "Upload PDF" button in the web interface to add research papers.
2. **Auto-Indexing**: The system automatically builds the FAISS index from your PDFs using local HuggingFace embeddings (offline, no API required).
3. **Query**: Use the search bar to ask questions about your uploaded papers.
4. **Analysis**: View detailed answers and concise summaries side-by-side, orchestrated by CrewAI agents powered by Llama 3.3 on Groq.
