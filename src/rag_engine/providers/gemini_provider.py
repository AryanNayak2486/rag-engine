import os
from google import genai
from rag_engine.providers.base import EmbeddingProvider, GenerationProvider


class GeminiEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model: str = "gemini-embedding-001", dim: int = 3072):
        api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self._dim = dim

    def embed(self, text: str) -> list[float]:
        response = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config={"task_type": "RETRIEVAL_DOCUMENT"}
        )
        return response.embeddings[0].values

    @property
    def dimension(self) -> int:
        return self._dim


class GeminiGenerationProvider(GenerationProvider):
    def __init__(self, model: str = "gemini-2.5-flash"):
        api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )
        return response.text
