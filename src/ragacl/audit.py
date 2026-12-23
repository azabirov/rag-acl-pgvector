"""Журнал доступа: кто что спросил и какие документы получил."""

from collections.abc import Iterable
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
