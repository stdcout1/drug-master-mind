"""Local model access: Ollama generation and local embeddings."""

from dmm.models.embeddings import Embedder
from dmm.models.ollama_client import LocalLLM, ModelError

__all__ = ["Embedder", "LocalLLM", "ModelError"]
