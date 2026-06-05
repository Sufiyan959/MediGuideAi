import os
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="AI Medical Report Analyzer",
    layout="wide"
)

st.title("🩺 AI Medical Report Analyzer")

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

# -----------------------------
# LOAD LLM
# -----------------------------

@st.cache_resource
def load_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.2,
        max_tokens=1024,
        api_key=GROQ_API_KEY
    )

# -----------------------------
# FILE UPLOAD
# -----------------------------

uploaded_file = st.file_uploader(
    "Upload Medical Report PDF",
    type=["pdf"]
)

if uploaded_file:

    # Save uploaded pdf

    file_path = f"temp_{uploaded_file.name}"

    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF Uploaded Successfully")

    # -----------------------------
    # LOAD PDF
    # -----------------------------

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    # -----------------------------
    # SPLIT INTO CHUNKS
    # -----------------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = splitter.split_documents(documents)

    # -----------------------------
    # CREATE VECTOR STORE
    # -----------------------------

    embeddings = load_embeddings()

    vector_db = FAISS.from_documents(
        docs,
        embeddings
    )

    retriever = vector_db.as_retriever(
        search_kwargs={"k": 5}
    )

    llm = load_llm()

    # -----------------------------
    # CHAT HISTORY
    # -----------------------------

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # -----------------------------
    # USER QUESTION
    # -----------------------------

    query = st.chat_input(
        "Ask about the uploaded report..."
    )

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

            with st.spinner("Analyzing Report..."):

                try:

                    retrieved_docs = retriever.invoke(query)

                    context = "\n\n".join(
                        doc.page_content
                        for doc in retrieved_docs
                    )

                    prompt = f"""
You are an expert Medical Report Analysis Assistant.

You are given medical report context and a user question.

REPORT CONTEXT:
{context}

USER QUESTION:
{query}

RULES:

1. Always answer based ONLY on the report context.
2. Never hallucinate or invent values.
3. If information is not available, say:
   "This information is not available in the uploaded report."
4. Do not provide medical diagnosis.
5. You may discuss:

   * abnormal findings
   * possible risks
   * possible conditions
   * specialist recommendations
   * lifestyle suggestions
6. Keep answers concise unless detailed analysis is requested.

IMPORTANT:

Determine the user's intent first.

If the user asks:

* "What is the patient name?"
  → Return only patient name.

* "What is the glucose level?"
  → Return glucose value and reference range if available.

* "What is the HbA1c value?"
  → Return HbA1c value only with brief explanation.

* "List all abnormal values"
  → Return only abnormal values.

* "Explain this report"
  → Provide full report analysis.

* "What are the risks?"
  → Provide health risk assessment only.

* "Which doctor should I consult?"
  → Recommend appropriate specialist based on abnormal findings.

* "What lifestyle changes should be made?"
  → Provide lifestyle suggestions only.

* "Summarize my report"
  → Provide concise summary.

When the user requests complete analysis, use:

1. Abnormal Findings
2. Health Risk Assessment
3. Specialist Recommendation
4. Lifestyle Suggestions

Otherwise answer ONLY the specific question asked.

Answer:

"""

                    response = llm.invoke(prompt)

                    answer = response.content

                except Exception as e:

                    answer = f"Error: {str(e)}"

                st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )