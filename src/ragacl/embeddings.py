import math
import re
from hashlib import blake2b
from typing import Protocol

import httpx

from ragacl.config import EMBEDDING_DIM, Settings


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    model: str

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAICompatibleEmbedder:
    """Ollama, vLLM, TEI или облако: у всех одинаковый метод /embeddings."""

    def __init__(self, client: httpx.AsyncClient, model: str, batch_size: int = 32) -> None:
        self.model = model
        self._client = client
        self._batch_size = batch_size

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            try:
                response = await self._client.post(
                    "embeddings", json={"model": self.model, "input": batch}
                )
                response.raise_for_status()
                items = sorted(response.json()["data"], key=lambda item: item["index"])
                received = [item["embedding"] for item in items]
            except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
                raise EmbeddingError(f"Сервис эмбеддингов недоступен: {error!r}") from error
            if len(received) != len(batch) or any(len(v) != EMBEDDING_DIM for v in received):
                raise EmbeddingError(
                    f"Модель {self.model} должна вернуть {len(batch)} векторов "
                    f"размерности {EMBEDDING_DIM}"
                )
            vectors.extend(received)
        return vectors


class HashEmbedder:
    """Детерминированные векторы из буквенных триграмм.

    Ловит общие части слов, но не смысл: «отпуск» и «отдых» для него не связаны.
    Качество поиска с ним измерять нельзя.
    """

    model = "hash-trigram-v1"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    @staticmethod
    def _embed(text: str) -> list[float]:
        vector = [0.0] * EMBEDDING_DIM
        for word in re.findall(r"\w+", text.lower().replace("ё", "е")):
            padded = f" {word} "
            for i in range(len(padded) - 2):
                digest = blake2b(padded[i : i + 3].encode(), digest_size=8).digest()
                bucket = int.from_bytes(digest)
                vector[bucket % EMBEDDING_DIM] += 1.0 if bucket >> 63 else -1.0
        norm = math.sqrt(sum(x * x for x in vector))
        # Нулевой вектор не имеет косинусного расстояния, поэтому не возвращаем его.
        return [x / norm for x in vector] if norm else [1.0] + [0.0] * (EMBEDDING_DIM - 1)


def build_embedder(settings: Settings, client: httpx.AsyncClient) -> Embedder:
    if settings.embedding_provider == "hash":
        return HashEmbedder()
    return OpenAICompatibleEmbedder(client, settings.embedding_model)


def embedding_client(settings: Settings) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=settings.embedding_base_url.rstrip("/") + "/",
        headers={"Authorization": f"Bearer {settings.embedding_api_key.get_secret_value()}"},
        timeout=120,
    )
