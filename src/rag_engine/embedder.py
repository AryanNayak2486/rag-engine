import requests

OLLAMA_BASE_URL = "http://localhost:11434"


def embed_text(text: str, task_type: str | None = None) -> list[float]:
    """
    Generates a vector embedding using a local Ollama model.
    task_type is accepted but unused (kept for interface compatibility
    with cloud providers like Gemini that use it).
    """
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={
            "model": "nomic-embed-text",
            "prompt": text
        }
    )
    response.raise_for_status()
    return response.json()["embedding"]
