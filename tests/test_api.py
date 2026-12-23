import json
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any
from uuid import UUID

import httpx
import jwt
import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from conftest import url_for
from ragacl.answering import NOT_FOUND
from ragacl.api import create_app
from ragacl.auth import TokenService
from ragacl.config import Settings
from ragacl.db import UnsafeDatabaseRole
from ragacl.llm import LLMError

SECRET = "test-secret-" * 4


class FakeLLM:
    """Отвечает заранее заданным текстом и запоминает, что ей отправили."""

    def __init__(self) -> None:
        self.reply: dict[str, Any] | str | Exception = {}
        self.prompt = ""

    async def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        self.prompt = user
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)

    def fragment_number(self, content: str) -> int:
        before = self.prompt[: self.prompt.index(content)]
        return before.count("[Фрагмент ")


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
async def api(llm: FakeLLM, users: dict[str, UUID]) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        Settings(
            _env_file=None,
            database_url=url_for("ragacl_app"),
            jwt_secret=SECRET,
            embedding_provider="hash",
        ),
        llm=llm,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://api") as client,
    ):
        yield client


def auth(user_id: UUID) -> dict[str, str]:
    return {"Authorization": f"Bearer {TokenService(SECRET).issue(user_id)}"}


async def test_documents_and_search_respect_access(
    api: httpx.AsyncClient, users: dict[str, UUID]
) -> None:
    question = {"question": "Оклад старшего разработчика", "limit": 20}
    for login, allowed in (("olga", False), ("irina", True)):
        documents = await api.get("/documents", headers=auth(users[login]))
        found = await api.post("/search", json=question, headers=auth(users[login]))
        assert ("hr/grades.md" in documents.text) is allowed
        assert ("270 000" in found.text) is allowed


async def test_ask_returns_verified_citation(
    api: httpx.AsyncClient, llm: FakeLLM, users: dict[str, UUID]
) -> None:
    question = {"question": "Какие суточные за границей?"}
    llm.reply = {"found": False, "answer": "", "citations": []}
    await api.post("/ask", json=question, headers=auth(users["olga"]))
    number = llm.fragment_number("Суточные составляют")
    llm.reply = {
        "found": True,
        "answer": "5 000 рублей в день.",
        "citations": [
            {"fragment": number, "quote": "5 000 рублей в день за границей"},
            {"fragment": number, "quote": "суточные за границей не ограничены"},
            {"fragment": 99, "quote": "5 000 рублей в день за границей"},
        ],
    }
    body = (await api.post("/ask", json=question, headers=auth(users["olga"]))).json()

    assert body["found"] is True
    assert [(c["source"], c["clause"]) for c in body["citations"]] == [
        ("common/business-trips.md", "2.1")
    ]


async def test_answer_without_real_quote_becomes_refusal(
    api: httpx.AsyncClient, llm: FakeLLM, users: dict[str, UUID]
) -> None:
    llm.reply = {
        "found": True,
        "answer": "Компания оплачивает обеды.",
        "citations": [{"fragment": 1, "quote": "компания оплачивает обеды сотрудникам"}],
    }
    response = await api.post(
        "/ask", json={"question": "Оплачивают ли обеды?"}, headers=auth(users["olga"])
    )
    assert response.json() == {"found": False, "answer": NOT_FOUND, "citations": []}


async def test_closed_document_reaches_neither_prompt_nor_refusal(
    api: httpx.AsyncClient, llm: FakeLLM, users: dict[str, UUID]
) -> None:
    llm.reply = {"found": False, "answer": "", "citations": []}
    closed = await api.post(
        "/ask",
        json={"question": "Какой оклад у старшего разработчика?"},
        headers=auth(users["olga"]),
    )
    assert "270 000" not in llm.prompt and "Грейды" not in llm.prompt
    absent = await api.post(
        "/ask", json={"question": "Какая погода на Марсе?"}, headers=auth(users["olga"])
    )
    assert closed.json() == absent.json()


async def log_entries(engine: AsyncEngine, count: int) -> list[tuple[Any, ...]]:
    async with engine.connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT user_id, action, question, sources FROM access_log"
                " ORDER BY id DESC LIMIT :count"
            ),
            {"count": count},
        )
        return [tuple(row) for row in reversed(rows.all())]


async def test_search_answer_and_refusal_are_logged(
    api: httpx.AsyncClient, llm: FakeLLM, users: dict[str, UUID], admin_engine: AsyncEngine
) -> None:
    question = "Какие суточные за границей?"
    olga = auth(users["olga"])
    found = await api.post("/search", json={"question": question, "limit": 20}, headers=olga)
    llm.reply = {"found": False, "answer": "", "citations": []}
    await api.post("/ask", json={"question": question}, headers=olga)
    llm.reply = {
        "found": True,
        "answer": "5 000 рублей в день.",
        "citations": [
            {
                "fragment": llm.fragment_number("Суточные составляют"),
                "quote": "5 000 рублей в день за границей",
            }
        ],
    }
    await api.post("/ask", json={"question": question}, headers=olga)

    shown = list(dict.fromkeys(fragment["source"] for fragment in found.json()))
    assert await log_entries(admin_engine, 3) == [
        (users["olga"], "search", question, shown),
        (users["olga"], "ask", question, []),
        (users["olga"], "ask", question, ["common/business-trips.md"]),
    ]


async def test_nothing_is_shown_when_log_is_unavailable(
    api: httpx.AsyncClient, users: dict[str, UUID], admin_engine: AsyncEngine
) -> None:
    async with admin_engine.begin() as connection:
        await connection.execute(text("ALTER TABLE access_log RENAME TO access_log_broken"))
    try:
        with pytest.raises(DBAPIError, match="access_log"):
            await api.post("/search", json={"question": "отпуск"}, headers=auth(users["olga"]))
    finally:
        async with admin_engine.begin() as connection:
            await connection.execute(text("ALTER TABLE access_log_broken RENAME TO access_log"))


async def test_invalid_tokens_are_rejected(api: httpx.AsyncClient, users: dict[str, UUID]) -> None:
    user = users["olga"]
    unsigned = jwt.encode({"sub": str(user), "exp": 9999999999}, "", algorithm="none")
    tokens = [
        None,
        "мусор".encode().hex(),
        unsigned,
        TokenService("x" * 40).issue(user),
        TokenService(SECRET).issue(user, ttl=timedelta(seconds=-1)),
        jwt.encode({"sub": str(user)}, SECRET, algorithm="HS256"),
        jwt.encode({"sub": "olga", "exp": 9999999999}, SECRET, algorithm="HS256"),
    ]
    for token in tokens:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        assert (await api.get("/documents", headers=headers)).status_code == 401


@pytest.mark.parametrize("reply", [LLMError("http://internal:11434 упал"), "не json", {"a": 1}])
async def test_model_failure_is_503_without_details(
    reply: Any, api: httpx.AsyncClient, llm: FakeLLM, users: dict[str, UUID]
) -> None:
    llm.reply = reply
    response = await api.post(
        "/ask", json={"question": "Какой отпуск?"}, headers=auth(users["olga"])
    )
    assert response.status_code == 503
    assert "internal" not in response.text


@pytest.mark.parametrize(
    "body",
    [
        {"question": "  "},
        {"question": "а" * 1001},
        {"question": "отпуск", "limit": 0},
        {"question": "отпуск\0"},
    ],
)
async def test_bad_input_is_422(
    body: dict[str, Any], api: httpx.AsyncClient, users: dict[str, UUID]
) -> None:
    response = await api.post("/search", json=body, headers=auth(users["olga"]))
    assert response.status_code == 422


async def test_api_does_not_start_as_superuser(admin_engine: AsyncEngine) -> None:
    app = create_app(
        Settings(
            _env_file=None,
            database_url=admin_engine.url.render_as_string(hide_password=False),
            jwt_secret=SECRET,
            embedding_provider="hash",
        )
    )
    with pytest.raises(UnsafeDatabaseRole):
        async with app.router.lifespan_context(app):
            pass
