import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import inngest
import inngest.fast_api

from rag_engine.pdf_loader import load_pdf
from rag_engine.chunker import chunk_text
from rag_engine.vector_store import init_collection, store_chunks, search
from rag_engine.providers.factory import get_embedding_provider, get_generation_provider
from rag_engine.inngest_functions import inngest_client, ingest_pdf_workflow

app = FastAPI(title="RAG Engine API")

from fastapi.middleware.cors import CORSMiddleware
 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://rag-engine-eta.vercel.app/"],  # Vite's default dev server port
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Providers are chosen once at startup based on EMBED_PROVIDER / LLM_PROVIDER
# env vars (defaulting to Ollama). Swapping providers requires no code changes.
embedding_provider = get_embedding_provider()
generation_provider = get_generation_provider()

init_collection(dim=embedding_provider.dimension)

inngest.fast_api.serve(app, inngest_client, [ingest_pdf_workflow])


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


@app.post("/ingest")
async def ingest_pdf_sync(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    save_path = os.path.join(UPLOAD_DIR, file.filename)
    contents = await file.read()
    with open(save_path, "wb") as f:
        f.write(contents)

    text = load_pdf(save_path)
    if not text.strip():
        raise HTTPException(status_code=422, detail="No extractable text found in PDF.")

    chunks = chunk_text(text)
    embeddings = [embedding_provider.embed(c) for c in chunks]
    store_chunks(chunks, embeddings, source_name=file.filename)

    return {
        "filename": file.filename,
        "chunks_stored": len(chunks),
        "status": "success"
    }


@app.post("/ingest-async")
async def ingest_pdf_async(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    save_path = os.path.join(UPLOAD_DIR, file.filename)
    contents = await file.read()
    with open(save_path, "wb") as f:
        f.write(contents)

    await inngest_client.send(
        inngest.Event(
            name="rag/pdf.uploaded",
            data={"file_path": save_path, "source_name": file.filename},
        )
    )

    return {
        "filename": file.filename,
        "status": "queued",
        "message": "Ingestion started as a durable background workflow."
    }


@app.post("/query")
async def query(request: QueryRequest):
    q_vector = embedding_provider.embed(request.question)
    retrieved = search(q_vector, top_k=request.top_k)

    if not retrieved:
        return {"answer": "No documents have been ingested yet.", "sources": []}

    context = "\n\n".join(retrieved)
    prompt = f"""You are a helpful assistant. Answer the user's question using ONLY the provided context below. If the context doesn't contain the answer, say "I cannot find the answer in the provided document."

Context:
{context}

Question: {request.question}
Answer:"""

    answer = generation_provider.generate(prompt)

    return {"answer": answer, "sources": retrieved}


@app.get("/health")
async def health():
    return {"status": "ok"}