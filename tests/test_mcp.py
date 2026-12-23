"""ИИ-помощник получает ровно те права, что и сотрудник, чей у него токен."""

import os
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import timedelta
from uuid import UUID, uuid4

import httpx
import pytest
from mcp import Client, StdioServerParameters
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from conftest import url_for
from ragacl.api import create_app
from ragacl.auth import TokenService
from ragacl.config import Settings
from ragacl.mcp_server import create_server

SECRET = "test-secret-" * 4
QUESTION = {"question": "Оклад старшего разработчика", "limit": 20}

Connect = Callable[[str], AbstractAsyncContextManager[Client]]


@pytest.fixture
async def connect(users: dict[str, UUID]) -> AsyncIterator[Connect]:
    app = create_app(
        Settings(
            _env_file=None,
            database_url=url_for("ragacl_app"),
            jwt_secret=SECRET,
            embedding_provider="hash",
        )
    )

    @asynccontextmanager
    async def connected(token: str) -> AsyncIterator[Client]:
        settings = Settings(_env_file=None, ragacl_token=token, api_url="http://api")
        async with Client(create_server(settings, httpx.ASGITransport(app))) as client:
            yield client

    async with app.router.lifespan_context(app):
        yield connected


async def test_assistant_sees_only_documents_of_its_owner(
    connect: Connect, users: dict[str, UUID]
) -> None:
    for login, allowed in (("olga", False), ("irina", True)):
        async with connect(TokenService(SECRET).issue(users[login])) as client:
            found = await client.call_tool("search_documents", QUESTION)
            documents = await client.call_tool("list_documents", {})
        assert not found.is_error and not documents.is_error
        assert found.structured_content["fragments"]
        assert ("270 000" in str(found.structured_content)) is allowed
        assert ("hr/grades.md" in str(documents.structured_content)) is allowed


async def test_assistant_search_is_logged_under_owner(
    connect: Connect, users: dict[str, UUID], admin_engine: AsyncEngine
) -> None:
    async with connect(TokenService(SECRET).issue(users["irina"])) as client:
        await client.call_tool("search_documents", QUESTION)
    async with admin_engine.connect() as connection:
        last = (
            await connection.execute(
                text("SELECT user_id, action, question FROM access_log ORDER BY id DESC LIMIT 1")
            )
        ).one()
    assert tuple(last) == (users["irina"], "search", QUESTION["question"])


async def test_tools_are_read_only(connect: Connect, users: dict[str, UUID]) -> None:
    async with connect(TokenService(SECRET).issue(users["olga"])) as client:
        tools = (await client.list_tools()).tools
    assert {tool.name for tool in tools} == {"search_documents", "list_documents"}
    assert all(tool.annotations and tool.annotations.read_only_hint for tool in tools)


async def test_expired_token_is_explained(connect: Connect, users: dict[str, UUID]) -> None:
    expired = TokenService(SECRET).issue(users["olga"], ttl=timedelta(seconds=-1))
    async with connect(expired) as client:
        result = await client.call_tool("list_documents", {})
    assert result.is_error and "истёк" in result.content[0].text


async def test_command_works_over_stdio() -> None:
    """Так сервер запускает настоящий помощник: отдельным процессом, без API и базы."""
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "ragacl.cli", "mcp"],
        env={
            **os.environ,
            "RAGACL_TOKEN": TokenService(SECRET).issue(uuid4()),
            "API_URL": "http://127.0.0.1:9",
        },
    )
    async with Client(server) as client:
        assert len((await client.list_tools()).tools) == 2
        result = await client.call_tool("list_documents", {})
    assert result.is_error and "не отвечает" in result.content[0].text
