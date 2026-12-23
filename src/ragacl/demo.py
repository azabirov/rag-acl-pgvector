"""Страница для показа: один вопрос от имени разных сотрудников.

Отдельный процесс, который играет роль корпоративного входа: выдаёт токен выбранному
сотруднику и передаёт вопрос обычному API. Пароля здесь нет, поэтому запускать его можно
только на своём компьютере. В самом API входа без токена не существует.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from ragacl.auth import TokenService
from ragacl.config import Settings
from ragacl.models import User

STATIC = Path(__file__).parent / "static"
# Вымышленные сотрудники из corpus/access.yaml.
PEOPLE = {
    "olga": ("Ольга", "сотрудник"),
    "irina": ("Ирина", "HR"),
    "sergey": ("Сергей", "финансы"),
    "anton": ("Антон", "ИТ"),
    "director": ("Директор", "все отделы"),
}


class DocumentOut(BaseModel):
    title: str
    source: str


class PersonOut(BaseModel):
    login: str
    name: str
    role: str
    documents: list[DocumentOut]


class DemoQuestion(BaseModel):
    login: str
    question: str


@dataclass(frozen=True, slots=True)
class Demo:
    engine: AsyncEngine
    tokens: TokenService
    api: httpx.AsyncClient

    async def user_ids(self) -> dict[str, UUID]:
        async with AsyncSession(self.engine) as session:
            rows = await session.scalars(select(User).where(User.login.in_(PEOPLE), User.is_active))
            return {user.login: user.id for user in rows}

    async def call(self, user_id: UUID, method: str, path: str, **kwargs: Any) -> httpx.Response:
        token = self.tokens.issue(user_id)
        try:
            return await self.api.request(
                method, path, headers={"Authorization": f"Bearer {token}"}, **kwargs
            )
        except httpx.HTTPError as error:
            raise HTTPException(502, "API не отвечает") from error


def demo(request: Request) -> Demo:
    result: Demo = request.app.state.demo
    return result


DemoDep = Annotated[Demo, Depends(demo)]


def create_app(
    settings: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    """transport передаётся в тестах, чтобы не поднимать API на порту."""
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        tokens = TokenService(config.require("jwt_secret"))
        engine = create_async_engine(config.require("ingest_database_url"), pool_pre_ping=True)
        # Чуть дольше, чем API ждёт модель: пусть ошибку объяснит он сам.
        timeout = config.llm_timeout_seconds + 20
        try:
            async with httpx.AsyncClient(
                base_url=config.api_url, timeout=timeout, transport=transport
            ) as api:
                app.state.demo = Demo(engine, tokens, api)
                yield
        finally:
            await engine.dispose()

    app = FastAPI(title="Страница для показа", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def protect(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.get("/people")
    async def people(deps: DemoDep) -> list[PersonOut]:
        """Сотрудники и документы, которые API показал каждому из них."""
        ids = await deps.user_ids()
        logins = [login for login in PEOPLE if login in ids]
        replies = await asyncio.gather(
            *(deps.call(ids[login], "GET", "/documents") for login in logins)
        )
        if any(reply.is_error for reply in replies):
            raise HTTPException(502, "API не отдал список документов")
        return [
            PersonOut(
                login=login,
                name=PEOPLE[login][0],
                role=PEOPLE[login][1],
                documents=[DocumentOut(**document) for document in reply.json()],
            )
            for login, reply in zip(logins, replies, strict=True)
        ]

    @app.post("/ask")
    async def ask(body: DemoQuestion, deps: DemoDep) -> Response:
        """Ответ API без изменений, вместе с кодом ошибки."""
        user_id = (await deps.user_ids()).get(body.login)
        if user_id is None:
            raise HTTPException(404, "Такого сотрудника нет")
        reply = await deps.call(user_id, "POST", "/ask", json={"question": body.question})
        return Response(reply.content, reply.status_code, media_type="application/json")

    @app.get("/", include_in_schema=False)
    async def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC))
    return app
