import requests

OLLAMA_BASE_URL = "http://localhost:11434"


def generate_answer(prompt: str, model: str = "llama3.2:1b") -> str:
    """
    Sends a prompt to a local Ollama model and returns the generated text.
    """
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False
        }
    )
    response.raise_for_status()
    return response.json()["response"]
