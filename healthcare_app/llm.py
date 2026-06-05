

import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


# ==========================================
# Load Environment Variables
# ==========================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")


# ==========================================
# Load LLM
# ==========================================

print("Loading LLM...")

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.2,
    max_tokens=1024,
    api_key=GROQ_API_KEY
)

print("LLM Loaded Successfully")


# ==========================================
# Load Embedding Model
# ==========================================

print("Loading Embedding Model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding Model Loaded Successfully")


# ==========================================
# Load FAISS Database
# ==========================================

DB_FAISS_PATH = "vectorstore/db_faiss"

print("Loading FAISS Database...")

db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)

print("FAISS Database Loaded Successfully")


# ==========================================
# Create Retriever
# ==========================================

retriever = db.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)


# ==========================================
# Medical Prompt
# ==========================================

prompt = ChatPromptTemplate.from_template(
"""
You are a medical knowledge assistant.

Use ONLY the information provided in the context.

If the answer is not available in the context, say:

"I couldn't find that information in the medical knowledge base."

Context:
{context}

Question:
{input}

Instructions:
- Give a clear answer.
- Explain medical terms simply.
- Do not make up information.
- Use only the retrieved context.

Answer:
"""
)


# ==========================================
# Create RAG Chain
# ==========================================

document_chain = create_stuff_documents_chain(
    llm,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    document_chain
)

print("\nMedical RAG Assistant Ready")
print("Type 'exit' to quit.\n")


# ==========================================
# Chat Loop
# ==========================================

while True:

    query = input("Ask Question: ")

    if query.lower() == "exit":
        print("Goodbye!")
        break

    try:

        response = rag_chain.invoke(
            {"input": query}
        )

        print("\nAnswer:")
        print(response["answer"])

    except Exception as e:

        print("\nError:")
        print(e)

