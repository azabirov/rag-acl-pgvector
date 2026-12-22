"""Временная база для измерений: создаётся с нуля и удаляется в конце."""

import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from sqlalchemy import URL, make_url, text
from sqlalchemy.ext.asyncio import create_async_engine

ROOT = Path(__file__).parent.parent
ADMIN_URL = make_url(
    os.environ.get(
        "TEST_ADMIN_DATABASE_URL",
        "postgresql+asyncpg://postgres:postgres@localhost:5432/postgres",
    )
)


@asynccontextmanager
async def temporary_database(name: str) -> AsyncIterator[URL]:
    """Возвращает адрес базы с применёнными миграциями, от имени суперпользователя."""
    roles = (ROOT / "db/init/01-roles.sql").read_text(encoding="utf-8")
    admin = create_async_engine(ADMIN_URL, isolation_level="AUTOCOMMIT")
    async with admin.connect() as connection:
        await connection.execute(text(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))
        await connection.execute(text(f"CREATE DATABASE {name}"))
        await connection.execute(text(roles))
    url = ADMIN_URL.set(database=name)
    try:
        await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=ROOT,
            env={
                **os.environ,
                "MIGRATION_DATABASE_URL": url.render_as_string(hide_password=False),
            },
            check=True,
        )
        yield url
    finally:
        async with admin.connect() as connection:
            await connection.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
        await admin.dispose()


def as_role(url: URL, role: str) -> URL:
    """Пароли локальных ролей совпадают с именами, см. db/init/01-roles.sql."""
    return url.set(username=role, password=role)
