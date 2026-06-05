
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


# Load Environment Variables

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found in .env file")
    st.stop()

# Streamlit Page

st.set_page_config(
    page_title="Medical RAG Assistant",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Medical RAG Assistant")
st.markdown("Ask questions from your Medical Knowledge Base (Merck Manual of Diagnosis and Therapy)")

# Load Embeddings

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

# Load FAISS

@st.cache_resource
def load_faiss():

    embeddings = load_embeddings()

    db = FAISS.load_local(
        "vectorstore/db_faiss",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return db


# Load LLM

@st.cache_resource
def load_llm():

    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.2,
        max_tokens=1024,
        api_key=GROQ_API_KEY
    )


# Create RAG Chain

@st.cache_resource
def get_rag_chain():

    llm = load_llm()

    db = load_faiss()

    retriever = db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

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

    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    rag_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    return rag_chain


rag_chain = get_rag_chain()


# Chat History

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User Input

query = st.chat_input("Ask a medical question...")

if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner("Searching medical knowledge base..."):

            try:

                response = rag_chain.invoke(
                    {
                        "input": query
                    }
                )

                answer = response["answer"]

            except Exception as e:

                answer = f"Error: {str(e)}"

            st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )
