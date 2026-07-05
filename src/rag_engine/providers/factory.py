import os
from rag_engine.providers.base import EmbeddingProvider, GenerationProvider


def get_embedding_provider() -> EmbeddingProvider:
    """
    Reads EMBED_PROVIDER from the environment and returns the matching
    provider instance. Defaults to Ollama (local, no API key needed).
    """
    provider_name = os.getenv("EMBED_PROVIDER", "ollama").lower()

    if provider_name == "ollama":
        from rag_engine.providers.ollama_provider import OllamaEmbeddingProvider
        return OllamaEmbeddingProvider()

    if provider_name == "gemini":
        from rag_engine.providers.gemini_provider import GeminiEmbeddingProvider
        return GeminiEmbeddingProvider()

    if provider_name == "jina":
        from rag_engine.providers.jina_provider import JinaEmbeddingProvider
        return JinaEmbeddingProvider()

    raise ValueError(f"Unknown EMBED_PROVIDER: {provider_name}")


def get_generation_provider() -> GenerationProvider:
    """
    Reads LLM_PROVIDER from the environment and returns the matching
    provider instance. Defaults to Ollama (local, no API key needed).
    """
    provider_name = os.getenv("LLM_PROVIDER", "ollama").lower()

    if provider_name == "ollama":
        from rag_engine.providers.ollama_provider import OllamaGenerationProvider
        return OllamaGenerationProvider()

    if provider_name == "gemini":
        from rag_engine.providers.gemini_provider import GeminiGenerationProvider
        return GeminiGenerationProvider()

    if provider_name == "groq":
        from rag_engine.providers.groq_provider import GroqGenerationProvider
        return GroqGenerationProvider()

    raise ValueError(f"Unknown LLM_PROVIDER: {provider_name}")