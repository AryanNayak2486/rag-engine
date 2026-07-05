import os
import requests
from rag_engine.providers.base import EmbeddingProvider

class JinaEmbeddingProvider(EmbeddingProvider):
    def __init__(self):
        self.api_key = os.getenv("JINA_API_KEY")
        self.url = "https://api.jina.ai/v1/embeddings"
        self.model = "jina-embeddings-v3"

    @property
    def dimension(self):
        return 1024  # jina-embeddings-v3 default output size

    def embed(self, text: str):
        response = requests.post(
            self.url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model, "input": [text]},
        )
        response.raise_for_status()
        return response.json()["data"][0]["embedding"]