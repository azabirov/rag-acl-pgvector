from dataclasses import replace
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from conftest import CORPUS
from ragacl.embeddings import EmbeddingError, HashEmbedder
from ragacl.ingest import parse_markdown, read_folder, sync_documents
from ragacl.models import Chunk, Document
from ragacl.readers import DocumentError
from test_access import visible_sources


class CountingEmbedder(HashEmbedder):
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.texts += texts
        return await super().embed(texts)


class BrokenEmbedder(HashEmbedder):
    model = "broken"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingError("нет связи")


async def test_second_run_changes_nothing(
    users: dict[str, UUID], ingest_engine: AsyncEngine
) -> None:
    embedder = CountingEmbedder()
    report = await sync_documents(ingest_engine, embedder, read_folder(CORPUS))

    assert embedder.texts == []
    assert (report.deleted_chunks, report.changed_access) == (0, [])


async def test_only_changed_clause_is_embedded(
    users: dict[str, UUID], ingest_engine: AsyncEngine
) -> None:
    sources = read_folder(CORPUS)
    index = next(i for i, s in enumerate(sources) if s.source_key == "common/vacation.md")
    body = sources[index].body.replace("до 15 декабря", "до 1 декабря")
    sources[index] = replace(sources[index], body=body)

    embedder = CountingEmbedder()
    report = await sync_documents(ingest_engine, embedder, sources)

    assert len(embedder.texts) == 1
    assert "до 1 декабря" in embedder.texts[0]
    assert report.deleted_chunks == 1


async def test_new_model_recomputes_all_vectors(
    users: dict[str, UUID], ingest_engine: AsyncEngine
) -> None:
    embedder = CountingEmbedder()
    embedder.model = "another-model"
    report = await sync_documents(ingest_engine, embedder, read_folder(CORPUS))

    async with AsyncSession(ingest_engine) as session:
        models = set(await session.scalars(select(Chunk.embedding_model)))
    assert report.reused_chunks == 0
    assert models == {"another-model"}


async def test_removed_file_disappears_with_chunks(
    users: dict[str, UUID], ingest_engine: AsyncEngine
) -> None:
    sources = [s for s in read_folder(CORPUS) if s.source_key != "hr/grades.md"]
    report = await sync_documents(ingest_engine, HashEmbedder(), sources)

    async with AsyncSession(ingest_engine) as session:
        assert not await session.scalar(
            select(func.count()).select_from(Document).where(Document.source_key == "hr/grades.md")
        )
        assert not await session.scalar(
            select(func.count()).select_from(Chunk).where(Chunk.heading.like("Грейды%"))
        )
    assert report.deleted_documents == 1


async def test_access_is_revoked_even_if_embeddings_fail(
    users: dict[str, UUID], ingest_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    sources = [
        replace(s, access=frozenset({"finance"})) if s.source_key == "common/security.md" else s
        for s in read_folder(CORPUS)
    ]
    with pytest.raises(EmbeddingError):
        await sync_documents(ingest_engine, BrokenEmbedder(), sources)

    assert "common/security.md" not in await visible_sources(app_engine, users["olga"])
    assert "common/security.md" in await visible_sources(app_engine, users["sergey"])


async def test_unknown_group_stops_before_any_change(
    users: dict[str, UUID], ingest_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    broken = replace(read_folder(CORPUS)[0], access=frozenset({"emploees"}))
    with pytest.raises(DocumentError, match="неизвестные группы"):
        await sync_documents(ingest_engine, HashEmbedder(), [broken])

    assert len(await visible_sources(app_engine, users["director"])) == 8


@pytest.mark.parametrize(
    "raw",
    [
        "Текст без заголовка",
        "---\ntitle: Без прав\n---\nТекст",
        "---\ntitle: Пустые права\naccess: []\n---\nТекст",
        "---\ntitle: Строка\naccess: hr\n---\nТекст",
        "---\naccess: [hr]\n---\nТекст",
        "---\ntitle: [\n---\nТекст",
    ],
)
def test_document_without_valid_header_is_rejected(raw: str) -> None:
    with pytest.raises(DocumentError):
        parse_markdown("a.md", raw)


def test_empty_folder_does_not_wipe_database(tmp_path: Path) -> None:
    with pytest.raises(DocumentError, match=r"нет файлов"):
        read_folder(tmp_path)
