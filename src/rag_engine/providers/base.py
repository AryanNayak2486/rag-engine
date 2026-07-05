from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """
    Interface every embedding provider must implement.
    Callers depend only on this contract, never on a specific provider,
    so swapping Ollama <-> OpenAI <-> Gemini requires no changes
    anywhere else in the codebase.
    """

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Return a vector embedding for the given text."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the output vector dimension for this provider's model."""
        raise NotImplementedError


class GenerationProvider(ABC):
    """
    Interface every text-generation provider must implement.
    """

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Return a generated text response for the given prompt."""
        raise NotImplementedError
