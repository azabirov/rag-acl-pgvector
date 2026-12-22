import asyncio
from collections.abc import Coroutine
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from ragacl.auth import TokenService
from ragacl.config import Settings
from ragacl.embeddings import EmbeddingError, build_embedder, embedding_client
from ragacl.ingest import DocumentError, read_folder, sync_access, sync_documents
from ragacl.models import User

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
    """Синхронизировать папку: пользователей из access.yaml и документы .md.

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
def token(login: str) -> None:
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
        typer.echo(tokens.issue(user_id))

    _run(run())


if __name__ == "__main__":
    app()
