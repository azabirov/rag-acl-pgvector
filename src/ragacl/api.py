import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from ragacl import audit
from ragacl.answering import AnswerService
from ragacl.auth import InvalidToken, TokenService
from ragacl.config import Settings
from ragacl.db import assert_rls_enforced, user_connection
from ragacl.embeddings import Embedder, EmbeddingError, build_embedder, embedding_client
from ragacl.llm import LLM, LLMError, OpenAICompatibleLLM, llm_client
from ragacl.retrieval import Fragment, HybridRetriever

logger = logging.getLogger("ragacl")

# Нулевой символ PostgreSQL в тексте не хранит, и без проверки запрос падал бы с ошибкой 500.
Question = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=3, max_length=1000, pattern=r"^[^\x00]*$"),
]


class SearchRequest(BaseModel):
    question: Question
    limit: int = Field(default=5, ge=1, le=20)


class FragmentOut(BaseModel):
    document_id: UUID
    title: str
    source: str
    clause: str | None
    content: str
    score: float
    semantic_place: int | None
    lexical_place: int | None


class AskRequest(BaseModel):
    question: Question


class CitationOut(BaseModel):
    document_id: UUID
    title: str
    source: str
    clause: str | None
    quote: str


class AskResponse(BaseModel):
    found: bool
    answer: str
    citations: list[CitationOut]


class DocumentOut(BaseModel):
    id: UUID
    title: str
    source: str


@dataclass(frozen=True, slots=True)
class Services:
    engine: AsyncEngine
    tokens: TokenService
    retriever: HybridRetriever
    answers: AnswerService


def services(request: Request) -> Services:
    result: Services = request.app.state.services
    return result


ServicesDep = Annotated[Services, Depends(services)]
bearer = HTTPBearer(auto_error=False)


def current_user(
    deps: ServicesDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> UUID:
    try:
        if credentials is None:
            raise InvalidToken("Нужен токен")
        return deps.tokens.user_id(credentials.credentials)
    except InvalidToken as error:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, str(error), headers={"WWW-Authenticate": "Bearer"}
        ) from error


UserDep = Annotated[UUID, Depends(current_user)]


def create_app(
    settings: Settings | None = None, embedder: Embedder | None = None, llm: LLM | None = None
) -> FastAPI:
    """embedder и llm передаются в тестах, в работе они строятся из настроек."""
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        tokens = TokenService(config.require("jwt_secret"))
        engine = create_async_engine(config.require("database_url"), pool_pre_ping=True)
        try:
            await assert_rls_enforced(engine)
            async with embedding_client(config) as vectors, llm_client(config) as chat:
                retriever = HybridRetriever(
                    engine,
                    embedder or build_embedder(config, vectors),
                    config.search_candidates,
                    config.rrf_k,
                    config.lexical_weight,
                    config.exact_search_limit,
                    config.hnsw_ef_search,
                )
                answers = AnswerService(
                    retriever,
                    llm or OpenAICompatibleLLM(chat, config.llm_model, config.llm_reasoning_effort),
                    config.answer_fragments,
                )
                app.state.services = Services(engine, tokens, retriever, answers)
                yield
        finally:
            await engine.dispose()

    app = FastAPI(title="RAG с правами доступа", version="0.1.0", lifespan=lifespan)

    async def model_unavailable(request: Request, error: Exception) -> JSONResponse:
        # Подробности только в логе: в них бывают внутренние адреса.
        logger.error("%s", error)
        return JSONResponse({"detail": "Сервис моделей недоступен"}, status_code=503)

    app.add_exception_handler(EmbeddingError, model_unavailable)
    app.add_exception_handler(LLMError, model_unavailable)

    @app.get("/health")
    async def health(deps: ServicesDep) -> dict[str, str]:
        async with deps.engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        return {"status": "ok"}

    @app.get("/documents")
    async def documents(deps: ServicesDep, user_id: UserDep) -> list[DocumentOut]:
        """Документы, которые доступны пользователю."""
        async with user_connection(deps.engine, user_id) as connection:
            rows = await connection.execute(
                text("SELECT id, title, source_key AS source FROM documents ORDER BY source_key")
            )
            return [DocumentOut(**row) for row in rows.mappings()]

    @app.post("/search")
    async def search(body: SearchRequest, deps: ServicesDep, user_id: UserDep) -> list[FragmentOut]:
        """Гибридный поиск без языковой модели."""
        fragments = await deps.retriever.search(user_id, body.question, body.limit)
        await audit.record(deps.engine, user_id, "search", body.question, fragments)
        return [_fragment_out(fragment) for fragment in fragments]

    @app.post("/ask")
    async def ask(body: AskRequest, deps: ServicesDep, user_id: UserDep) -> AskResponse:
        """Ответ с цитатами или честный отказ."""
        answer = await deps.answers.answer(user_id, body.question)
        shown = [citation.fragment for citation in answer.citations]
        await audit.record(deps.engine, user_id, "ask", body.question, shown)
        return AskResponse(
            found=answer.found,
            answer=answer.text,
            citations=[
                CitationOut(
                    document_id=c.fragment.document_id,
                    title=c.fragment.title,
                    source=c.fragment.source_key,
                    clause=c.fragment.clause,
                    quote=c.quote,
                )
                for c in answer.citations
            ],
        )

    return app


def _fragment_out(fragment: Fragment) -> FragmentOut:
    return FragmentOut(
        document_id=fragment.document_id,
        title=fragment.title,
        source=fragment.source_key,
        clause=fragment.clause,
        content=fragment.content,
        score=fragment.score,
        semantic_place=fragment.semantic_place,
        lexical_place=fragment.lexical_place,
    )
