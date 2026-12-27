import asyncio
import shutil
from dataclasses import replace
from pathlib import Path
from uuid import UUID

import docx
import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from conftest import CORPUS
from ragacl.embeddings import EmbeddingError, HashEmbedder
from ragacl.ingest import ingest_folder, parse_markdown, read_folder, sync_documents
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


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return Path(shutil.copytree(CORPUS, tmp_path / "corpus"))


def fire(folder: Path, login: str) -> None:
    path = folder / "access.yaml"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line for line in lines if login not in line), encoding="utf-8")


async def test_broken_file_does_not_keep_access_of_fired_user(
    users: dict[str, UUID], folder: Path, ingest_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    fire(folder, "irina")
    (folder / "hr/new.docx").write_bytes(b"broken")
    (folder / "hr/new.docx.yaml").write_text("title: Новый\naccess: [hr]\n", encoding="utf-8")
    report = await ingest_folder(ingest_engine, HashEmbedder(), folder)

    assert [problem.source_key for problem in report.problems] == ["hr/new.docx"]
    assert await visible_sources(app_engine, users["irina"]) == set()
    assert len(await visible_sources(app_engine, users["director"])) == 8


async def test_two_imports_at_once_do_not_break_each_other(
    folder: Path, admin_engine: AsyncEngine, ingest_engine: AsyncEngine
) -> None:
    async with admin_engine.begin() as connection:
        await connection.execute(text("TRUNCATE users, groups, documents CASCADE"))
    reports = await asyncio.gather(
        *(ingest_folder(ingest_engine, HashEmbedder(), folder) for _ in range(3))
    )
    # Работу делает первая загрузка, остальные видят готовый результат.
    assert sorted(report.embedded_chunks for report in reports)[:2] == [0, 0]


async def test_broken_document_keeps_text_but_gets_new_rights(
    users: dict[str, UUID], folder: Path, ingest_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    """Файл .docx испортили и одновременно забрали у финансов."""
    document = docx.Document()
    document.add_paragraph("1.1. Лимит 5 000 рублей.")
    document.save(str(folder / "limits.docx"))
    card = folder / "limits.docx.yaml"
    card.write_text("title: Лимиты\naccess: [finance, hr]\n", encoding="utf-8")
    await ingest_folder(ingest_engine, HashEmbedder(), folder)
    assert "limits.docx" in await visible_sources(app_engine, users["sergey"])

    (folder / "limits.docx").write_bytes(b"broken")
    card.write_text("title: Лимиты\naccess: [hr]\n", encoding="utf-8")
    await ingest_folder(ingest_engine, HashEmbedder(), folder)
    assert "limits.docx" not in await visible_sources(app_engine, users["sergey"])
    assert "limits.docx" in await visible_sources(app_engine, users["irina"])


async def test_document_with_unreadable_rights_is_hidden(
    users: dict[str, UUID], folder: Path, ingest_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    path = folder / "common/security.md"
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace("access:", "acess:"), encoding="utf-8")
    await ingest_folder(ingest_engine, HashEmbedder(), folder)
    assert "common/security.md" not in await visible_sources(app_engine, users["director"])

    path.write_text(original, encoding="utf-8")
    report = await ingest_folder(ingest_engine, HashEmbedder(), folder)
    assert "common/security.md" in await visible_sources(app_engine, users["olga"])
    assert report.embedded_chunks == 0  # текст никуда не девался


async def test_unknown_group_gives_no_access(
    users: dict[str, UUID], ingest_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    sources = [
        replace(s, access=frozenset({"emploees", "hr"}))
        if s.source_key == "common/security.md"
        else s
        for s in read_folder(CORPUS)
    ]
    report = await sync_documents(ingest_engine, HashEmbedder(), sources)

    assert "неизвестные группы ['emploees']" in str(report.problems[0])
    assert "common/security.md" not in await visible_sources(app_engine, users["olga"])
    assert "common/security.md" in await visible_sources(app_engine, users["irina"])


@pytest.mark.parametrize(
    "content", ["", "users:", "users: {}", "users: [olga]", "users: {olga: hr}", "a: ["]
)
async def test_broken_access_file_does_not_disable_everyone(
    content: str,
    users: dict[str, UUID],
    folder: Path,
    ingest_engine: AsyncEngine,
    app_engine: AsyncEngine,
) -> None:
    (folder / "access.yaml").write_text(content, encoding="utf-8")
    with pytest.raises(DocumentError, match=r"access\.yaml"):
        await ingest_folder(ingest_engine, HashEmbedder(), folder)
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
