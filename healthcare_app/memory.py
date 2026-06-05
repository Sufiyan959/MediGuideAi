import os

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

# Paths
DATA_PATH = "data"
DB_FAISS_PATH = "vectorstore/db_faiss"

os.makedirs("vectorstore", exist_ok=True)

# Load PDFs
print("Loading PDFs...")

loader = DirectoryLoader(
    DATA_PATH,
    glob="*.pdf",
    loader_cls=PyPDFLoader
)

documents = loader.load()

print(f"Loaded {len(documents)} pages")

# Create Chunks
print("Creating Chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

# Embedding Model
print("Loading Embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create FAISS
print("Creating FAISS Database...")

db = FAISS.from_documents(
    chunks,
    embeddings
)

db.save_local(DB_FAISS_PATH)

print(f"FAISS saved at: {DB_FAISS_PATH}")
print("Done!")