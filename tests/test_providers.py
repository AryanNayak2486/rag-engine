import pytest
from rag_engine.providers.base import EmbeddingProvider, GenerationProvider
from rag_engine.providers.ollama_provider import OllamaEmbeddingProvider, OllamaGenerationProvider
from rag_engine.providers.factory import get_embedding_provider, get_generation_provider


def test_ollama_embedding_provider_implements_interface():
    provider = OllamaEmbeddingProvider()
    assert isinstance(provider, EmbeddingProvider)
    assert provider.dimension == 768


def test_ollama_generation_provider_implements_interface():
    provider = OllamaGenerationProvider()
    assert isinstance(provider, GenerationProvider)


def test_cannot_instantiate_abstract_base_directly():
    with pytest.raises(TypeError):
        EmbeddingProvider()


def test_factory_defaults_to_ollama(monkeypatch):
    monkeypatch.delenv("EMBED_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    embed_provider = get_embedding_provider()
    gen_provider = get_generation_provider()
    assert isinstance(embed_provider, OllamaEmbeddingProvider)
    assert isinstance(gen_provider, OllamaGenerationProvider)


def test_factory_raises_on_unknown_provider(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "not-a-real-provider")
    with pytest.raises(ValueError):
        get_embedding_provider()
