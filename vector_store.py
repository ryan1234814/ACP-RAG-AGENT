import os
import json
import google.generativeai as genai
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "sample_papers")
DB_PATH = os.path.join(os.path.dirname(__file__), "faiss_index")

# Configure Google Generative AI if an environment variable is present.
# Do NOT hardcode API keys.
## Load env from multiple likely locations
load_dotenv()  # current working directory (e.g., project root)
_pkg_env = os.path.join(os.path.dirname(__file__), ".env")
_root_env = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
for _candidate in (_pkg_env, _root_env):
    if os.path.exists(_candidate):
        load_dotenv(_candidate, override=False)
_API_KEY = os.getenv("GOOGLE_API_KEY", "")
if _API_KEY:
    genai.configure(api_key=_API_KEY)

def _get_embeddings():
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
    except ImportError as e:
        raise ImportError(
            "Missing dependency 'langchain-google-genai'. Install project requirements with: "
            "pip install -r requirements.txt"
        ) from e
    # Pass the API key explicitly to avoid any fallback to ADC (Application Default Credentials)
    return GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=_API_KEY)

def _list_pdfs(data_dir: str):
    if not os.path.exists(data_dir):
        return []
    return [f for f in os.listdir(data_dir) if f.lower().endswith(".pdf")]

def build_vector_store():
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(
            f"DATA_DIR not found: {DATA_DIR}. Create this directory and add PDF files to proceed."
        )

    pdfs = _list_pdfs(DATA_DIR)
    if not pdfs:
        raise FileNotFoundError(
            f"No PDF files found in {DATA_DIR}. Add at least one .pdf to build the vector store."
        )

    if not _API_KEY:
        raise EnvironmentError(
            "GOOGLE_API_KEY environment variable is not set. Set it before building embeddings."
        )

    documents = []
    for file in pdfs:
        try:
            loader = PyPDFLoader(os.path.join(DATA_DIR, file))
            documents.extend(loader.load())
        except Exception as e:
            # Skip unreadable PDFs but continue building with others
            print(f"Warning: failed to load {file}: {e}")

    if not documents:
        raise ValueError("No documents could be loaded from PDFs. Ensure files are readable.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(documents)

    embeddings = _get_embeddings()
    db = FAISS.from_documents(docs, embeddings)
    # Ensure DB_PATH directory exists (FAISS will create it if not present)
    os.makedirs(DB_PATH, exist_ok=True)
    db.save_local(DB_PATH)
    return db

def get_vector_store(force_rebuild: bool = False):
    if os.path.exists(DB_PATH) and not force_rebuild:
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
        "GOOGLE_API_KEY_PRESENT": bool(_API_KEY),
    }
    return info

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Vector store utilities")
    parser.add_argument("--diagnose", action="store_true", help="Print diagnostic info as JSON")
    parser.add_argument("--build", action="store_true", help="Build the vector store if possible")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild the FAISS index from PDFs")
    args = parser.parse_args()

    if args.diagnose:
        print(json.dumps(diagnose(), indent=2))

    if args.build:
        try:
            db = get_vector_store(force_rebuild=args.rebuild)
            print("Vector store is ready at:", os.path.abspath(DB_PATH))
        except Exception as e:
            print("Build failed:", e)