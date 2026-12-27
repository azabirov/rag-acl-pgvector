"""Журналу можно верить, только если API не способен его прочитать, исправить или подделать."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from ragacl.audit import Entry, purge, read_log
from ragacl.cli import format_entry
from ragacl.db import user_connection

INSERT = "INSERT INTO access_log (action, question, sources) VALUES ('ask', 'вопрос', '{}')"


@pytest.mark.parametrize(
    "statement",
    [
        "SELECT * FROM access_log",
        "UPDATE access_log SET question = 'x'",
        "DELETE FROM access_log",
        "TRUNCATE access_log",
        "INSERT INTO access_log (user_id, action, question, sources)"
        " VALUES (gen_random_uuid(), 'ask', 'вопрос', '{}')",
        "INSERT INTO access_log (created_at, action, question, sources)"
        " VALUES ('2020-01-01', 'ask', 'вопрос', '{}')",
    ],
)
async def test_api_can_only_append(
    statement: str, users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    with pytest.raises(DBAPIError, match="permission denied"):
        async with user_connection(app_engine, users["director"]) as connection:
            await connection.execute(text(statement))


async def test_database_fills_in_the_user(
    users: dict[str, UUID], app_engine: AsyncEngine, admin_engine: AsyncEngine
) -> None:
    async with user_connection(app_engine, users["olga"]) as connection:
        await connection.execute(text(INSERT))
    async with admin_engine.connect() as connection:
        last = await connection.scalar(
            text("SELECT user_id FROM access_log ORDER BY id DESC LIMIT 1")
        )
    assert last == users["olga"]


async def test_entry_without_user_is_rejected(app_engine: AsyncEngine) -> None:
    with pytest.raises(DBAPIError, match="null value"):
        async with app_engine.begin() as connection:
            await connection.execute(text(INSERT))


async def test_loader_cannot_read_questions(ingest_engine: AsyncEngine) -> None:
    with pytest.raises(DBAPIError, match="permission denied"):
        async with ingest_engine.connect() as connection:
            await connection.execute(text("SELECT * FROM access_log"))


async def test_log_can_be_filtered_by_user_and_document(
    users: dict[str, UUID], app_engine: AsyncEngine, admin_engine: AsyncEngine
) -> None:
    async with admin_engine.begin() as connection:
        await connection.execute(text("TRUNCATE access_log"))
    for login, source in (("olga", "a.md"), ("irina", "a.md"), ("irina", "b.md")):
        async with user_connection(app_engine, users[login]) as connection:
            await connection.execute(
                text(
                    "INSERT INTO access_log (action, question, sources)"
                    " VALUES ('ask', 'вопрос', ARRAY[:source])"
                ),
                {"source": source},
            )

    async def found(**filters: str) -> list[tuple[str, list[str]]]:
        return [(e.login, e.sources) for e in await read_log(admin_engine, **filters)]

    assert await found() == [("irina", ["b.md"]), ("irina", ["a.md"]), ("olga", ["a.md"])]
    assert await found(source="a.md") == [("irina", ["a.md"]), ("olga", ["a.md"])]
    assert await found(login="irina", source="a.md") == [("irina", ["a.md"])]
    assert await found(login="nobody") == []


async def test_purge_removes_only_old_entries(
    users: dict[str, UUID], admin_engine: AsyncEngine
) -> None:
    async with admin_engine.begin() as connection:
        await connection.execute(text("TRUNCATE access_log"))
        for days in (0, 29, 31, 400):
            await connection.execute(
                text(
                    "INSERT INTO access_log (created_at, user_id, action, question, sources)"
                    " VALUES (now() - make_interval(days => :days), :user, 'ask', :question, '{}')"
                ),
                {"days": days, "user": users["olga"], "question": f"{days} дней назад"},
            )

    assert await purge(admin_engine, timedelta(days=30)) == 2
    assert [e.question for e in await read_log(admin_engine)] == ["29 дней назад", "0 дней назад"]


def test_question_cannot_control_the_terminal() -> None:
    entry = Entry(datetime.now(UTC), "olga", "ask", "отпуск\x1b[2J\nирина", [])
    line = format_entry(entry)
    assert "\x1b" not in line and "\n" not in line
    assert line.endswith("«отпуск [2J ирина» → ничего не показано")
