import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from core.config import settings
import asyncio
from typing import List, Dict, Any

class AsyncOllamaClient:
    """Async client for Ollama API."""

    def __init__(self):
        self.client = httpx.AsyncClient(base_url=settings.ollama_base_url, timeout=60.0)

    @retry(
        retry=retry_if_exception_type(httpx.HTTPError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10)
    )
    async def generate(self, model: str, prompt: str, temperature: float = 0.0, max_tokens: int = 96) -> str:
        response = await self.client.post(
            "/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "options": {"temperature": temperature, "num_predict": max_tokens},
                "stream": False
            }
        )
        response.raise_for_status()
        return response.json()["response"]

    @retry(
        retry=retry_if_exception_type(httpx.HTTPError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10)
    )
    async def embed(self, text: str) -> List[float]:
        response = await self.client.post(
            "/api/embeddings",
            json={"model": settings.ollama_embedding_model, "prompt": text}
        )
        response.raise_for_status()
        return response.json()["embedding"]

    async def batch_embed(self, texts: List[str], semaphore: asyncio.Semaphore) -> List[List[float]]:
        async def embed_one(text: str) -> List[float]:
            async with semaphore:
                return await self.embed(text)

        tasks = [embed_one(text) for text in texts]
        return await asyncio.gather(*tasks, return_exceptions=True)

    async def close(self):
        await self.client.aclose()

# Global instance
ollama_client = AsyncOllamaClient()