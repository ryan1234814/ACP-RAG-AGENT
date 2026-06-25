import os
import json
import google.generativeai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

# Load dotenv at the very top
load_dotenv()

# Use absolute paths relative to the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "..", "data", "sample_papers")
DB_PATH = os.path.join(BASE_DIR, "..", "data", "faiss_index")

_API_KEY = os.getenv("GOOGLE_API_KEY", "")
if _API_KEY:
    genai.configure(api_key=_API_KEY)

def _get_embeddings():
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    except ImportError as e:
        raise ImportError(
            "Missing dependency 'sentence-transformers'. Install project requirements with: "
            "pip install sentence-transformers"
        ) from e
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def _list_pdfs(data_dir: str):
    if not os.path.exists(data_dir):
        return []
    return [f for f in os.listdir(data_dir) if f.lower().endswith(".pdf")]

def build_vector_store():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)
        return None

    pdfs = _list_pdfs(DATA_DIR)
    if not pdfs:
        return None



    documents = []
    for file in pdfs:
        try:
            loader = PyPDFLoader(os.path.join(DATA_DIR, file))
            documents.extend(loader.load())
        except Exception as e:
            print(f"Warning: failed to load {file}: {e}")

    if not documents:
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(documents)

    embeddings = _get_embeddings()
    db = FAISS.from_documents(docs, embeddings)
    os.makedirs(DB_PATH, exist_ok=True)
    db.save_local(DB_PATH)
    return db

def get_vector_store(force_rebuild: bool = False):
    index_file = os.path.join(DB_PATH, "index.faiss")
    if os.path.exists(index_file) and not force_rebuild:
        return FAISS.load_local(
            DB_PATH,
            _get_embeddings(),
            allow_dangerous_deserialization=True,
        )
    else:
        return build_vector_store()

def diagnose():
    pdfs = _list_pdfs(DATA_DIR) if os.path.exists(DATA_DIR) else []
    info = {
        "DATA_DIR": os.path.abspath(DATA_DIR),
        "DATA_DIR_EXISTS": os.path.exists(DATA_DIR),
        "PDF_COUNT": len(pdfs),
        "PDF_FILENAMES": pdfs,
        "DB_PATH": os.path.abspath(DB_PATH),
        "DB_EXISTS": os.path.exists(DB_PATH),
        "INDEX_FILE_EXISTS": os.path.exists(os.path.join(DB_PATH, "index.faiss")),
        "GOOGLE_API_KEY_PRESENT": bool(_API_KEY),
    }
    return info
