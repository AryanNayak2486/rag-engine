import os
import streamlit as st

from rag_engine.pdf_loader import load_pdf
from rag_engine.chunker import chunk_text
from rag_engine.vector_store import init_collection, store_chunks, search
from rag_engine.providers.factory import get_embedding_provider, get_generation_provider

embedding_provider = get_embedding_provider()
generation_provider = get_generation_provider()

st.set_page_config(page_title="RAG Engine", page_icon="📄")
st.title("📄 RAG Engine")

if "ingested" not in st.session_state:
    st.session_state.ingested = False

# ---------- INGEST SECTION ----------
st.header("1. Upload a PDF")
uploaded_file = st.file_uploader("Choose a PDF", type="pdf")

if uploaded_file and st.button("Ingest PDF"):
    with st.spinner("Loading and chunking PDF..."):
        temp_path = f"uploads/{uploaded_file.name}"
        os.makedirs("uploads", exist_ok=True)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        text = load_pdf(temp_path)
        chunks = chunk_text(text)

    with st.spinner(f"Generating embeddings for {len(chunks)} chunks..."):
        embeddings = [embedding_provider.embed(c) for c in chunks]

    with st.spinner("Storing in vector database..."):
        init_collection(dim=embedding_provider.dimension)
        store_chunks(chunks, embeddings, source_name=uploaded_file.name)

    st.session_state.ingested = True
    st.success(f"✅ Ingested {len(chunks)} chunks from {uploaded_file.name}")

# ---------- QUERY SECTION ----------
st.header("2. Ask a question")

if not st.session_state.ingested:
    st.info("Upload and ingest a PDF first.")
else:
    question = st.text_input("Your question")

    if question and st.button("Ask"):
        with st.spinner("Searching relevant chunks..."):
            q_vector = embedding_provider.embed(question)
            retrieved = search(q_vector, top_k=3)

        with st.expander("🔍 Retrieved chunks (sources used)"):
            for i, chunk in enumerate(retrieved, 1):
                st.markdown(f"**Chunk {i}:**")
                st.text(chunk[:500] + ("..." if len(chunk) > 500 else ""))

        with st.spinner("Generating answer..."):
            context = "\n\n".join(retrieved)
            prompt = f"""You are a helpful assistant. Answer the user's question using ONLY the provided context below. If the context doesn't contain the answer, say "I cannot find the answer in the provided document."

Context:
{context}

Question: {question}
Answer:"""
            answer = generation_provider.generate(prompt)

        st.header("✨ Answer")
        st.write(answer)