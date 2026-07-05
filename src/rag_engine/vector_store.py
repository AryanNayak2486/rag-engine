import os
import hashlib
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

COLLECTION = "documents"
_client = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        if qdrant_url:
            _client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        else:
            _client = QdrantClient(path="./qdrant_data")  # local fallback for dev
    return _client


def init_collection(dim: int = 768) -> None:
    client = get_client()
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION not in existing:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
        )


def make_point_id(source_name: str, chunk_text: str) -> str:
    raw = f"{source_name}:{chunk_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def store_chunks(chunks: list[str], embeddings: list[list[float]], source_name: str = "document") -> None:
    client = get_client()
    points = [
        PointStruct(
            id=make_point_id(source_name, chunk),
            vector=emb,
            payload={"text": chunk, "source": source_name}
        )
        for chunk, emb in zip(chunks, embeddings)
    ]
    client.upsert(collection_name=COLLECTION, points=points)


def search(query_vector: list[float], top_k: int = 3) -> list[str]:
    client = get_client()
    results = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=top_k
    )
    return [point.payload["text"] for point in results.points]