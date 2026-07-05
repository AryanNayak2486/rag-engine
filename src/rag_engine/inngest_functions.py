import inngest

from rag_engine.pdf_loader import load_pdf
from rag_engine.chunker import chunk_text
from rag_engine.embedder import embed_text
from rag_engine.vector_store import init_collection, store_chunks

inngest_client = inngest.Inngest(
    app_id="rag-engine",
    is_production=False,
)


@inngest_client.create_function(
    fn_id="ingest-pdf",
    trigger=inngest.TriggerEvent(event="rag/pdf.uploaded"),
)
async def ingest_pdf_workflow(ctx: inngest.Context) -> dict:
    file_path = ctx.event.data["file_path"]
    source_name = ctx.event.data["source_name"]

    def _load_and_chunk():
        text = load_pdf(file_path)
        return chunk_text(text)

    chunks = await ctx.step.run("load-and-chunk", _load_and_chunk)

    def _embed_all():
        return [embed_text(c) for c in chunks]

    embeddings = await ctx.step.run("generate-embeddings", _embed_all)

    def _store():
        init_collection(dim=768)
        store_chunks(chunks, embeddings, source_name=source_name)
        return {"chunks_stored": len(chunks)}

    result = await ctx.step.run("store-in-vector-db", _store)

    return {
        "source_name": source_name,
        "chunks_stored": result["chunks_stored"],
        "status": "success",
    }
