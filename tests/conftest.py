"""Тесты идут на настоящем PostgreSQL: RLS и планы запросов нельзя проверить на заглушках."""

import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import UUID

import pytest
import yaml
from sqlalchemy import make_url, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from ragacl.embeddings import HashEmbedder
from ragacl.ingest import read_folder, sync_access, sync_documents
from ragacl.models import User

ROOT = Path(__file__).parent.parent
CORPUS = Path(__file__).parent / "corpus"
# Своё имя базы позволяет запускать части тестов одновременно.
TEST_DB = os.environ.get("TEST_DATABASE_NAME", "ragacl_test")
ADMIN_URL = make_url(
    os.environ.get(
        "TEST_ADMIN_DATABASE_URL",
        "postgresql+asyncpg://postgres:postgres@localhost:5432/postgres",
    )
)


def url_for(user: str) -> str:
    return ADMIN_URL.set(username=user, password=user, database=TEST_DB).render_as_string(
        hide_password=False
    )


@pytest.fixture(scope="session")
async def database() -> AsyncIterator[None]:
    admin = create_async_engine(ADMIN_URL, isolation_level="AUTOCOMMIT")
    async with admin.connect() as connection:
        await connection.execute(text(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)"))
        await connection.execute(text(f"CREATE DATABASE {TEST_DB}"))
        await connection.execute(text((ROOT / "db/init/01-roles.sql").read_text(encoding="utf-8")))
    await admin.dispose()
    migration_url = ADMIN_URL.set(database=TEST_DB).render_as_string(hide_password=False)
    await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=ROOT,
        env={**os.environ, "MIGRATION_DATABASE_URL": migration_url},
        check=True,
    )
    yield


@pytest.fixture(scope="session")
async def admin_engine(database: None) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(ADMIN_URL.set(database=TEST_DB))
    yield engine
    await engine.dispose()


@pytest.fixture(scope="session")
async def ingest_engine(database: None) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(url_for("ragacl_ingest"))
    yield engine
    await engine.dispose()


@pytest.fixture(scope="session")
async def app_engine(database: None) -> AsyncIterator[AsyncEngine]:
    # Одно соединение на всех: так видно, если права предыдущего пользователя
    # остаются в соединении из пула.
    engine = create_async_engine(url_for("ragacl_app"), pool_size=1, max_overflow=0)
    yield engine
    await engine.dispose()


@pytest.fixture
async def users(ingest_engine: AsyncEngine) -> dict[str, UUID]:
    """Перед каждым тестом база приводится к содержимому папки tests/corpus."""
    access = yaml.safe_load((CORPUS / "access.yaml").read_text(encoding="utf-8"))
    await sync_access(ingest_engine, access["users"])
    await sync_documents(ingest_engine, HashEmbedder(), read_folder(CORPUS))
    async with AsyncSession(ingest_engine) as session:
        return {user.login: user.id for user in await session.scalars(select(User))}
