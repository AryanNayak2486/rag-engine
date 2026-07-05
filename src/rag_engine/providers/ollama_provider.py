import requests
from rag_engine.providers.base import EmbeddingProvider, GenerationProvider

OLLAMA_BASE_URL = "http://localhost:11434"


class OllamaEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model: str = "nomic-embed-text", dim: int = 768):
        self.model = model
        self._dim = dim

    def embed(self, text: str) -> list[float]:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": self.model, "prompt": text}
        )
        response.raise_for_status()
        return response.json()["embedding"]

    @property
    def dimension(self) -> int:
        return self._dim


class OllamaGenerationProvider(GenerationProvider):
    def __init__(self, model: str = "llama3.2:1b"):
        self.model = model

    def generate(self, prompt: str) -> str:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False}
        )
        response.raise_for_status()
        return response.json()["response"]
