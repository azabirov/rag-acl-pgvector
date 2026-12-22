"""Время гибридного поиска при широком и узком доступе.

Данные синтетические, векторы случайные: сравниваются планы запросов, а не
качество поиска. Запуск: uv run python benchmarks/latency.py
"""

import asyncio
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from sqlalchemy import make_url, text
from sqlalchemy.ext.asyncio import create_async_engine

from ragacl.config import EMBEDDING_DIM
from ragacl.retrieval import HybridRetriever

ROOT = Path(__file__).parent.parent
DB = "ragacl_benchmark"
ADMIN_URL = make_url(
    os.environ.get(
        "TEST_ADMIN_DATABASE_URL",
        "postgresql+asyncpg://postgres:postgres@localhost:5432/postgres",
    )
)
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
    "CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)",
    "VACUUM ANALYZE",
]


class RandomEmbedder:
    model = "random"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[random.random() - 0.5 for _ in range(EMBEDDING_DIM)] for _ in texts]


async def main() -> None:
    admin = create_async_engine(ADMIN_URL, isolation_level="AUTOCOMMIT")
    async with admin.connect() as connection:
        await connection.execute(text(f"DROP DATABASE IF EXISTS {DB} WITH (FORCE)"))
        await connection.execute(text(f"CREATE DATABASE {DB}"))
        await connection.execute(text((ROOT / "db/init/01-roles.sql").read_text(encoding="utf-8")))
    owner_url = ADMIN_URL.set(database=DB)
    await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=ROOT,
        env={
            **os.environ,
            "MIGRATION_DATABASE_URL": owner_url.render_as_string(hide_password=False),
        },
        check=True,
    )
    owner = create_async_engine(owner_url, isolation_level="AUTOCOMMIT")
    async with owner.connect() as connection:
        for statement in FILL:
            await connection.execute(text(statement))
        users = dict((await connection.execute(text("SELECT login, id FROM users"))).tuples().all())
    await owner.dispose()

    engine = create_async_engine(owner_url.set(username="ragacl_app", password="ragacl_app"))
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
    async with admin.connect() as connection:
        await connection.execute(text(f"DROP DATABASE {DB} WITH (FORCE)"))
    await admin.dispose()


asyncio.run(main())
