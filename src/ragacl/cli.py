import asyncio
from collections.abc import Coroutine
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from ragacl.audit import Entry, read_log
from ragacl.auth import TokenService
from ragacl.config import Settings
from ragacl.embeddings import EmbeddingError, build_embedder, embedding_client
from ragacl.ingest import read_folder, sync_access, sync_documents
from ragacl.models import User
from ragacl.readers import DocumentError

app = typer.Typer(no_args_is_help=True, help="Загрузка документов и служебные команды.")


def _run(coroutine: Coroutine[Any, Any, None]) -> None:
    try:
        asyncio.run(coroutine)
    except (DocumentError, EmbeddingError, RuntimeError) as error:
        typer.secho(f"Ошибка: {error}", fg="red", err=True)
        raise typer.Exit(1) from error


def _engine(settings: Settings) -> AsyncEngine:
    return create_async_engine(settings.require("ingest_database_url"))


@app.command()
def ingest(folder: Annotated[Path, typer.Argument(exists=True, file_okay=False)]) -> None:
    """Синхронизировать папку: пользователей из access.yaml и документы.

    Документы, которых больше нет в папке, удаляются из базы.
    """

    async def run() -> None:
        settings = Settings()
        sources = read_folder(folder)
        access = yaml.safe_load((folder / "access.yaml").read_text(encoding="utf-8"))
        engine = _engine(settings)
        try:
            await sync_access(engine, access["users"])
            async with embedding_client(settings) as client:
                report = await sync_documents(engine, build_embedder(settings, client), sources)
        finally:
            await engine.dispose()
        typer.echo(
            f"Документов: {report.documents}, удалено: {report.deleted_documents}. "
            f"Фрагменты: посчитано {report.embedded_chunks}, без изменений "
            f"{report.reused_chunks}, удалено {report.deleted_chunks}. "
            f"Права изменены: {len(report.changed_access)}."
        )

    _run(run())


@app.command()
def token(
    login: str, hours: Annotated[int, typer.Option(min=1, help="Срок действия в часах")] = 8
) -> None:
    """Выдать токен для локальной проверки."""

    async def run() -> None:
        settings = Settings()
        tokens = TokenService(settings.require("jwt_secret"))
        engine = _engine(settings)
        try:
            async with AsyncSession(engine) as session:
                user_id = await session.scalar(
                    select(User.id).where(User.login == login, User.is_active)
                )
        finally:
            await engine.dispose()
        if user_id is None:
            raise RuntimeError(f"Нет активного пользователя {login}")
        typer.echo(tokens.issue(user_id, timedelta(hours=hours)))

    _run(run())


@app.command()
def audit(
    login: Annotated[str | None, typer.Option(help="Только этот сотрудник")] = None,
    source: Annotated[str | None, typer.Option(help="Только обращения к этому документу")] = None,
    limit: Annotated[int, typer.Option(min=1)] = 50,
) -> None:
    """Показать журнал доступа. Подключается от имени администратора базы."""

    async def run() -> None:
        engine = create_async_engine(Settings().require("migration_database_url"))
        try:
            entries = await read_log(engine, login, source, limit)
        finally:
            await engine.dispose()
        for entry in entries:
            typer.echo(format_entry(entry))

    _run(run())


@app.command()
def mcp() -> None:
    """Запустить MCP-сервер для ИИ-помощника. Токен сотрудника берётся из RAGACL_TOKEN."""
    try:
        from ragacl.mcp_server import create_server
    except ModuleNotFoundError as error:
        typer.secho("Установите дополнение: uv sync --extra mcp", fg="red", err=True)
        raise typer.Exit(1) from error
    try:
        server = create_server()
    except RuntimeError as error:
        typer.secho(f"Ошибка: {error}", fg="red", err=True)
        raise typer.Exit(1) from error
    server.run()


def format_entry(entry: Entry) -> str:
    # Вопрос написал пользователь: управляющие символы из него могли бы
    # переписать вывод в терминале администратора.
    question = "".join(char if char.isprintable() else " " for char in entry.question)
    sources = ", ".join(entry.sources) or "ничего не показано"
    time = entry.created_at.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    return f"{time}  {entry.login}  {entry.action}  «{question}» → {sources}"


if __name__ == "__main__":
    app()
