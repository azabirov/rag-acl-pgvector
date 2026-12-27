"""Журнал доступа: кто что спросил и какие документы получил."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ragacl.db import user_connection
from ragacl.retrieval import Fragment

# Пользователя и время подставляет база, см. миграцию 0002.
APPEND = text(
    """
    INSERT INTO access_log (action, question, sources)
    VALUES (:action, :question, CAST(:sources AS text[]))
    """
)
READ = text(
    """
    SELECT l.created_at, coalesce(u.login, l.user_id::text) AS login,
           l.action, l.question, l.sources
    FROM access_log l
    LEFT JOIN users u ON u.id = l.user_id
    WHERE (CAST(:login AS text) IS NULL OR u.login = :login)
      AND (CAST(:source AS text) IS NULL OR :source = ANY (l.sources))
    ORDER BY l.id DESC
    LIMIT :limit
    """
)


async def record(
    engine: AsyncEngine,
    user_id: UUID,
    action: Literal["search", "ask"],
    question: str,
    shown: Iterable[Fragment],
) -> None:
    """Вызывается до отправки ответа: если запись не удалась, пользователь ничего не получит."""
    sources = list(dict.fromkeys(fragment.source_key for fragment in shown))
    async with user_connection(engine, user_id) as connection:
        await connection.execute(
            APPEND, {"action": action, "question": question, "sources": sources}
        )


@dataclass(frozen=True, slots=True)
class Entry:
    created_at: datetime
    login: str
    action: str
    question: str
    sources: list[str]


async def read_log(
    engine: AsyncEngine, login: str | None = None, source: str | None = None, limit: int = 50
) -> list[Entry]:
    """Последние записи, новые сверху. Нужны права администратора базы: у API их нет."""
    async with engine.connect() as connection:
        rows = await connection.execute(READ, {"login": login, "source": source, "limit": limit})
        return [Entry(**row) for row in rows.mappings()]


async def purge(engine: AsyncEngine, older_than: timedelta) -> int:
    """Удаляет старые записи и возвращает их число. Нужны права администратора базы."""
    async with engine.begin() as connection:
        result = await connection.execute(
            text("DELETE FROM access_log WHERE created_at < now() - CAST(:age AS interval)"),
            {"age": older_than},
        )
        return result.rowcount
