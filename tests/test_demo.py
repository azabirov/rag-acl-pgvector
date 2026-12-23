"""Страница для показа не должна видеть больше, чем обычный API."""

import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from conftest import url_for
from ragacl import api, demo
from ragacl.answering import NOT_FOUND
from ragacl.config import Settings
from ragacl.llm import LLMError


class QuotingLLM:
    """Находит оклад, только если фрагмент с ним попал в запрос."""

    broken = False

    async def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> str:
        if self.broken:
            raise LLMError("упала")
        quote = "оклад от 270 000 до 380 000 рублей"
        if quote not in user:
            return json.dumps({"found": False, "answer": "", "citations": []})
        number = user[: user.index(quote)].count("[Фрагмент ")
        return json.dumps(
            {
                "found": True,
                "answer": "От 270 000 до 380 000 рублей.",
                "citations": [{"fragment": number, "quote": quote}],
            }
        )


@pytest.fixture
def llm() -> QuotingLLM:
    return QuotingLLM()


@pytest.fixture
async def page(llm: QuotingLLM, users: dict[str, UUID]) -> AsyncIterator[httpx.AsyncClient]:
    settings = Settings(
        _env_file=None,
        database_url=url_for("ragacl_app"),
        ingest_database_url=url_for("ragacl_ingest"),
        jwt_secret="test-secret-" * 4,
        embedding_provider="hash",
        api_url="http://api",
    )
    backend = api.create_app(settings, llm=llm)
    frontend = demo.create_app(settings, transport=httpx.ASGITransport(backend))
    async with (
        backend.router.lifespan_context(backend),
        frontend.router.lifespan_context(frontend),
        httpx.AsyncClient(transport=httpx.ASGITransport(frontend), base_url="http://demo") as page,
    ):
        yield page


async def test_people_have_different_documents(page: httpx.AsyncClient) -> None:
    people = {person["login"]: person for person in (await page.get("/people")).json()}
    sources = {
        login: {document["source"] for document in person["documents"]}
        for login, person in people.items()
    }
    # anton есть только в corpus, в тестовых документах его нет
    assert list(people) == ["olga", "irina", "sergey", "director"]
    assert "hr/grades.md" in sources["irina"] and "hr/grades.md" not in sources["olga"]
    assert sources["olga"] < sources["director"]


async def test_same_question_gives_different_answers(page: httpx.AsyncClient) -> None:
    question = "Какой оклад у старшего разработчика?"
    irina = await page.post("/ask", json={"login": "irina", "question": question})
    olga = await page.post("/ask", json={"login": "olga", "question": question})
    assert irina.json()["found"] is True
    assert olga.json() == {"found": False, "answer": NOT_FOUND, "citations": []}


async def test_api_errors_reach_the_page(page: httpx.AsyncClient, llm: QuotingLLM) -> None:
    llm.broken = True
    failed = await page.post("/ask", json={"login": "olga", "question": "Какой отпуск?"})
    assert (failed.status_code, failed.json()) == (503, {"detail": "Сервис моделей недоступен"})
    assert (await page.post("/ask", json={"login": "olga", "question": ""})).status_code == 422


async def test_unknown_and_inactive_people_cannot_ask(
    page: httpx.AsyncClient, ingest_engine: AsyncEngine
) -> None:
    async with ingest_engine.begin() as connection:
        await connection.execute(text("UPDATE users SET is_active = false WHERE login = 'irina'"))
    for login in ("nobody", "irina"):
        reply = await page.post("/ask", json={"login": login, "question": "Какой отпуск?"})
        assert reply.status_code == 404


async def test_page_loads_only_own_scripts(page: httpx.AsyncClient) -> None:
    reply = await page.get("/")
    assert reply.status_code == 200
    assert "default-src 'self'" in reply.headers["content-security-policy"]


def test_api_itself_has_no_demo_login() -> None:
    paths = api.create_app(Settings(_env_file=None)).openapi()["paths"]
    assert set(paths) == {"/health", "/documents", "/search", "/ask"}
