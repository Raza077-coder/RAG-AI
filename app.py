# app.py - ALI AI PRO (Improved RAG)

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

st.set_page_config(page_title="ALI AI PRO", page_icon="🤖", layout="wide")
st.title("🤖 ALI AI PRO - Smart RAG Assistant")

uploaded_file = st.file_uploader("📂 Upload your PDF", type="pdf")

if uploaded_file is not None:
    
    # Save file
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    # Load PDF
    loader = PyPDFLoader("temp.pdf")
    docs = loader.load()
    st.success(f"✅ Loaded {len(docs)} pages")

    # 🔥 CHUNKING (IMPORTANT)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    documents = text_splitter.split_documents(docs)

    st.info(f"⚡ Created {len(documents)} chunks")

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Vector store
    vectorstore = FAISS.from_documents(documents, embeddings)
    st.success("✅ Vector store ready")

    # LLM
    llm = ChatOllama(
        model="llama3:latest",
        temperature=0
    )

    # Question
    question = st.text_input("💬 Ask a question from your PDF")

    if question:
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(question)

        context = "\n\n".join([doc.page_content for doc in docs])

        # 🔥 STRONG PROMPT
        prompt = f"""
You are a highly accurate AI assistant.

STRICT RULES:
- Answer ONLY from the given context
- Do NOT add extra knowledge
- If answer not found, say "I don't know"

Context:
{context}

Question:
{question}

Answer:
"""

        response = llm.invoke(prompt)

        st.success("✅ Answer:")
        st.write(response.content)