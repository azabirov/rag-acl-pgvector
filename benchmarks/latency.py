"""Время гибридного поиска при широком и узком доступе.

Данные синтетические, векторы случайные: сравниваются планы запросов, а не
качество поиска. Запуск: uv run python benchmarks/latency.py
"""

import asyncio
import random
import statistics
import time

from sqlalchemy import URL, text
from sqlalchemy.ext.asyncio import create_async_engine

from database import as_role, temporary_database
from ragacl.config import EMBEDDING_DIM
from ragacl.retrieval import HybridRetriever

DOCUMENTS, CHUNKS_PER_DOCUMENT, NARROW_DOCUMENTS = 2500, 20, 25
WARMUP, REQUESTS = 5, 40

FILL = [
    "INSERT INTO groups (slug) VALUES ('rest'), ('few')",
    "INSERT INTO users (login) VALUES ('wide'), ('narrow')",
    """INSERT INTO user_groups SELECT u.id, g.id FROM users u, groups g
       WHERE u.login = 'wide' OR g.slug = 'few'""",
    f"""INSERT INTO documents (source_key, title, content_hash)
        SELECT i, 'Документ', '' FROM generate_series(1, {DOCUMENTS}) i""",
    f"""INSERT INTO document_groups (document_id, group_id) SELECT d.id, g.id
        FROM documents d JOIN groups g
        ON g.slug = CASE WHEN d.source_key::int <= {NARROW_DOCUMENTS} THEN 'few' ELSE 'rest' END""",
    "DROP INDEX chunks_embedding_idx",
    f"""INSERT INTO chunks
            (document_id, ordinal, heading, content, content_hash, embedding_model, embedding)
        SELECT d.id, j, 'Раздел', 'Общий текст, слово' || (random() * 3000)::int, '', 'random',
               (SELECT array_agg(random() - 0.5) FROM generate_series(1, {EMBEDDING_DIM})
                WHERE d.id IS NOT NULL AND j > 0)::vector
        FROM documents d, generate_series(1, {CHUNKS_PER_DOCUMENT}) j""",
    "SET maintenance_work_mem = '1GB'",
    # Параллельной сборке индекса не хватает /dev/shm в контейнере Docker (64 МБ).
    "SET max_parallel_maintenance_workers = 0",
    "CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)",
    "VACUUM ANALYZE",
]


class RandomEmbedder:
    model = "random"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[random.random() - 0.5 for _ in range(EMBEDDING_DIM)] for _ in texts]


async def main() -> None:
    async with temporary_database("ragacl_latency") as url:
        await measure(url)


async def measure(url: URL) -> None:
    owner = create_async_engine(url, isolation_level="AUTOCOMMIT")
    async with owner.connect() as connection:
        for statement in FILL:
            await connection.execute(text(statement))
        rows = await connection.execute(text("SELECT login, id FROM users"))
        users = {login: user_id for login, user_id in rows}
    await owner.dispose()

    engine = create_async_engine(as_role(url, "ragacl_app"))
    print("| Доступ | Стратегия | Медиана, мс | Максимум, мс |\n|---|---|---|---|")
    for login, share in (("wide", "100%"), ("narrow", "1%")):
        for name, limit in (("HNSW", 0), ("точный перебор", 10**9)):
            random.seed(1)
            retriever = HybridRetriever(engine, RandomEmbedder(), exact_search_limit=limit)
            timings = []
            for _ in range(WARMUP + REQUESTS):
                question = f"слово{random.randint(1, 3000)}"
                start = time.perf_counter()
                await retriever.search(users[login], question, limit=10)
                timings.append((time.perf_counter() - start) * 1000)
            measured = timings[WARMUP:]
            print(f"| {share} | {name} | {statistics.median(measured):.0f} | {max(measured):.0f} |")
    await engine.dispose()


asyncio.run(main())
