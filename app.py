import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

# LangChain imports (latest style)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Load API key
load_dotenv()

st.set_page_config(page_title="PDF RAG App", page_icon="📚")
st.title("📚 Chat with your PDF (RAG)")

uploaded_file = st.file_uploader("tamil_pdf", type="pdf")

if uploaded_file:

    with st.spinner("Processing PDF..."):

        # Save file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            file_path = tmp_file.name

        # Load PDF
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        # Split text
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        docs = splitter.split_documents(documents)

        # Create embeddings
        embeddings = OpenAIEmbeddings()

        # Store in FAISS
        vectorstore = FAISS.from_documents(docs, embeddings)

        # Create retriever
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        # LLM
        llm = ChatOpenAI(
            temperature=0,
            model="gpt-4o-mini"  # cheap + fast
        )

        # QA Chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever
        )

        st.success("✅ PDF processed successfully!")

    # Ask questions
    query = st.text_input("Ask a question from the PDF")

    if query:
        with st.spinner("Thinking..."):
            response = qa_chain.run(query)

        st.write("### ✅ Answer:")
        st.write(response)
