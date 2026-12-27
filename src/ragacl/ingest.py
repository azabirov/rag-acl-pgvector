"""Синхронизация папки с документами и базы.

Пересчитываются только изменившиеся пункты, а права обновляются всегда,
даже если текст документа прежний.
"""

from collections import defaultdict
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import UUID

import yaml
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ragacl.chunking import split_document
from ragacl.embeddings import Embedder
from ragacl.models import Chunk, Document, DocumentGroup, Group, User, UserGroup
from ragacl.readers import READERS, DocumentError


@dataclass(frozen=True, slots=True)
class SourceDocument:
    source_key: str
    title: str
    access: frozenset[str]
    body: str

    @property
    def content_hash(self) -> str:
        return sha256(f"{self.title}\0{self.body}".encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Problem:
    """Файл, который не удалось загрузить. Права из его карточки всё равно действуют."""

    source_key: str
    message: str
    access: frozenset[str] = frozenset()

    def __str__(self) -> str:
        return f"{self.source_key}: {self.message}"


@dataclass(slots=True)
class SyncReport:
    documents: int = 0
    deleted_documents: int = 0
    embedded_chunks: int = 0
    reused_chunks: int = 0
    deleted_chunks: int = 0
    changed_access: list[str] = field(default_factory=list)
    problems: list[Problem] = field(default_factory=list)


def parse_markdown(source_key: str, raw: str) -> SourceDocument:
    parts = raw.replace("\r\n", "\n").split("---\n", 2)
    if len(parts) != 3 or parts[0].strip():
        raise DocumentError("в начале файла нужен блок с title и access")
    title, access = _parse_header(parts[1])
    return SourceDocument(source_key, title, access, parts[2].strip())


def _parse_header(raw: str) -> tuple[str, frozenset[str]]:
    """Документ без явного списка групп не загружается: доступ закрыт по умолчанию."""
    try:
        meta: Any = yaml.safe_load(raw)
    except yaml.YAMLError as error:
        raise DocumentError(f"ошибка в заголовке: {error}") from error
    if not isinstance(meta, dict) or not isinstance(meta.get("title"), str):
        raise DocumentError("не указан title")
    access = meta.get("access")
    if not isinstance(access, list) or not access or not all(isinstance(g, str) for g in access):
        raise DocumentError("access должен быть непустым списком групп")
    return meta["title"], frozenset(access)


def scan_folder(folder: Path) -> tuple[list[SourceDocument], list[Problem]]:
    """Читает все файлы. Ошибка в одном не мешает остальным."""
    documents: list[SourceDocument] = []
    problems: list[Problem] = []
    for path in sorted(folder.rglob("*")):
        # «~$имя.docx» Word создаёт, пока файл открыт.
        if path.suffix.lower() not in (".md", *READERS) or path.name.startswith("~$"):
            continue
        source_key = path.relative_to(folder).as_posix()
        access: frozenset[str] = frozenset()
        try:
            if path.suffix.lower() == ".md":
                documents.append(parse_markdown(source_key, _read_text(path)))
                continue
            title, access = _parse_header(_read_card(path))
            body = READERS[path.suffix.lower()](path).strip()
            if not body:
                raise DocumentError("в файле нет текста")
            # Название в начале файла уже есть в карточке. Отдельным фрагментом оно
            # мешало бы поиску.
            first, _, rest = body.partition("\n")
            body = rest if first.casefold() == title.casefold() else body
            documents.append(SourceDocument(source_key, title, access, body))
        except DocumentError as error:
            problems.append(Problem(source_key, str(error), access))
    if not documents and not problems:
        # Иначе опечатка в пути удалила бы все документы из базы.
        raise DocumentError(f"В папке {folder} нет файлов {', '.join(['.md', *READERS])}")
    return documents, problems


def read_folder(folder: Path) -> list[SourceDocument]:
    """Для тестов и измерений: любая ошибка останавливает чтение."""
    documents, problems = scan_folder(folder)
    if problems:
        raise DocumentError("\n".join(map(str, problems)))
    return documents


def read_users(folder: Path) -> dict[str, list[str]]:
    """Пустой или испорченный файл — ошибка: иначе он отключил бы всех сотрудников."""
    path = folder / "access.yaml"
    if not path.exists():
        raise DocumentError(f"Нет файла {path}")
    try:
        content: Any = yaml.safe_load(_read_text(path))
    except (yaml.YAMLError, DocumentError) as error:
        raise DocumentError(f"access.yaml: {error}") from error
    users = content.get("users") if isinstance(content, dict) else None
    if not isinstance(users, dict) or not users:
        raise DocumentError("access.yaml: нужен раздел users со списком сотрудников")
    for login, groups in users.items():
        if not isinstance(groups, list) or not all(isinstance(g, str) for g in groups):
            raise DocumentError(f"access.yaml: у {login} должен быть список групп")
    return {str(login): groups for login, groups in users.items()}


def _read_card(path: Path) -> str:
    """Название и доступ для Word и PDF лежат рядом: «отпуск.docx» и «отпуск.docx.yaml»."""
    card = path.with_name(path.name + ".yaml")
    if not card.exists():
        raise DocumentError(f"рядом нужен файл {card.name} с title и access")
    return _read_text(card)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise DocumentError(f"{path.name} сохранён не в UTF-8") from error


async def ingest_folder(engine: AsyncEngine, embedder: Embedder, folder: Path) -> SyncReport:
    """Сначала сотрудники, потом документы: сбой в файлах не должен помешать отзыву прав."""
    # Файлы читаются уже внутри очереди, иначе опоздавшая загрузка вернула бы старые права.
    # Очереди разные: отключение сотрудника не ждёт, пока другая загрузка считает векторы.
    async with _one_at_a_time(engine, "users"):
        await sync_access(engine, read_users(folder))
    async with _one_at_a_time(engine, "documents"):
        documents, problems = scan_folder(folder)
        return await sync_documents(engine, embedder, documents, problems)


@asynccontextmanager
async def _one_at_a_time(engine: AsyncEngine, name: str) -> AsyncIterator[None]:
    """Блокировку держит отдельная транзакция: если процесс упадёт, база снимет её сама."""
    async with engine.begin() as connection:
        await connection.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:name))"), {"name": f"ragacl:{name}"}
        )
        yield


async def sync_access(engine: AsyncEngine, users: dict[str, list[str]]) -> None:
    """Приводит пользователей и группы к описанию {логин: [группы]}.

    Пользователи, которых нет в описании, отключаются.
    """
    async with AsyncSession(engine) as session, session.begin():
        groups = {group.slug: group for group in await session.scalars(select(Group))}
        for slug in sorted({slug for slugs in users.values() for slug in slugs} - groups.keys()):
            groups[slug] = Group(slug=slug)
            session.add(groups[slug])
        known = {user.login: user for user in await session.scalars(select(User))}
        for login in users.keys() - known.keys():
            known[login] = User(login=login)
            session.add(known[login])
        await session.flush()
        await session.execute(delete(UserGroup))
        for login, user in known.items():
            user.is_active = login in users
            for slug in set(users.get(login, [])):
                session.add(UserGroup(user_id=user.id, group_id=groups[slug].id))


async def sync_documents(
    engine: AsyncEngine,
    embedder: Embedder,
    sources: list[SourceDocument],
    problems: Sequence[Problem] = (),
) -> SyncReport:
    """Делает базу копией набора документов: добавляет, обновляет, удаляет лишнее.

    У документа из problems остаётся прежний текст, но права берутся новые. Если прочитать
    их не удалось, документ скрыт от всех, пока файл не исправят.
    """
    report = SyncReport(problems=list(problems))
    access = {source.source_key: source.access for source in sources}
    access |= {problem.source_key: problem.access for problem in problems}
    async with AsyncSession(engine) as session:
        async with session.begin():
            groups = {group.slug: group.id for group in await session.scalars(select(Group))}
            stale = await session.scalars(
                select(Document).where(Document.source_key.not_in(access.keys()))
            )
            for document in stale:
                await session.delete(document)
                report.deleted_documents += 1

        for source in sources:
            # Неизвестная группа никому не даёт доступа, остальные группы действуют.
            if unknown := source.access - groups.keys():
                message = f"неизвестные группы {sorted(unknown)}"
                report.problems.append(Problem(source.source_key, message, source.access))

        # Права применяются до пересчёта эмбеддингов: если сервис моделей упадёт,
        # отозванный доступ всё равно будет отозван.
        async with session.begin():
            known = await session.execute(select(Document.source_key, Document.id))
            for source_key, document_id in known.all():
                await _sync_groups(
                    session, document_id, source_key, access[source_key], groups, report
                )

        for source in sources:
            async with session.begin():
                await _sync_document(session, embedder, source, groups, report)
            report.documents += 1
    return report


async def _sync_groups(
    session: AsyncSession,
    document_id: UUID,
    source_key: str,
    access: frozenset[str],
    groups: dict[str, UUID],
    report: SyncReport,
) -> None:
    wanted = {groups[slug] for slug in access & groups.keys()}
    current = set(
        await session.scalars(
            select(DocumentGroup.group_id).where(DocumentGroup.document_id == document_id)
        )
    )
    if wanted == current:
        return
    await session.execute(
        delete(DocumentGroup).where(
            DocumentGroup.document_id == document_id, DocumentGroup.group_id.not_in(wanted)
        )
    )
    session.add_all(DocumentGroup(document_id=document_id, group_id=g) for g in wanted - current)
    report.changed_access.append(source_key)


async def _sync_document(
    session: AsyncSession,
    embedder: Embedder,
    source: SourceDocument,
    groups: dict[str, UUID],
    report: SyncReport,
) -> None:
    document = await session.scalar(
        select(Document).where(Document.source_key == source.source_key).with_for_update()
    )
    if document is None:
        document = Document(source_key=source.source_key, title=source.title, content_hash="")
        session.add(document)
        await session.flush()
        await _sync_groups(session, document.id, source.source_key, source.access, groups, report)

    drafts = split_document(source.title, source.body)
    existing: defaultdict[str, list[Chunk]] = defaultdict(list)
    for chunk in await session.scalars(select(Chunk).where(Chunk.document_id == document.id)):
        # Векторы другой модели несравнимы с новыми, их нужно пересчитать.
        key = chunk.content_hash if chunk.embedding_model == embedder.model else ""
        existing[key].append(chunk)

    new = []
    for ordinal, draft in enumerate(drafts):
        if same := existing[draft.content_hash]:
            same.pop().ordinal = ordinal
            report.reused_chunks += 1
        else:
            new.append((ordinal, draft))

    vectors = await embedder.embed([draft.embedding_text for _, draft in new]) if new else []
    for (ordinal, draft), vector in zip(new, vectors, strict=True):
        session.add(
            Chunk(
                document_id=document.id,
                ordinal=ordinal,
                clause=draft.clause,
                heading=draft.heading,
                content=draft.content,
                content_hash=draft.content_hash,
                embedding_model=embedder.model,
                embedding=vector,
            )
        )
    report.embedded_chunks += len(new)

    for leftover in existing.values():
        for chunk in leftover:
            await session.delete(chunk)
            report.deleted_chunks += 1

    if document.content_hash != source.content_hash:
        document.title = source.title
        document.content_hash = source.content_hash
        document.updated_at = func.now()
