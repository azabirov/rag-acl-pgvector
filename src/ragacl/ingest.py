"""Синхронизация папки с документами и базы.

Пересчитываются только изменившиеся пункты, а права обновляются всегда,
даже если текст документа прежний.
"""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import UUID

import yaml
from sqlalchemy import delete, func, select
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


@dataclass(slots=True)
class SyncReport:
    documents: int = 0
    deleted_documents: int = 0
    embedded_chunks: int = 0
    reused_chunks: int = 0
    deleted_chunks: int = 0
    changed_access: list[str] = field(default_factory=list)


def parse_markdown(source_key: str, raw: str) -> SourceDocument:
    parts = raw.replace("\r\n", "\n").split("---\n", 2)
    if len(parts) != 3 or parts[0].strip():
        raise DocumentError(f"{source_key}: в начале файла нужен блок с title и access")
    return _build(source_key, parts[1], parts[2])


def read_file(source_key: str, path: Path) -> SourceDocument:
    """Название и доступ для Word и PDF лежат рядом: «отпуск.docx» и «отпуск.docx.yaml»."""
    card = path.with_name(path.name + ".yaml")
    if not card.exists():
        raise DocumentError(f"{source_key}: рядом нужен файл {card.name} с title и access")
    try:
        body = READERS[path.suffix.lower()](path)
    except DocumentError as error:
        raise DocumentError(f"{source_key}: {error}") from error
    if not body.strip():
        raise DocumentError(f"{source_key}: в файле нет текста")
    source = _build(source_key, card.read_text(encoding="utf-8"), body)
    # Название в начале файла уже есть в карточке. Отдельным фрагментом оно мешало бы поиску.
    first, _, rest = source.body.partition("\n")
    return replace(source, body=rest) if first.casefold() == source.title.casefold() else source


def _build(source_key: str, header: str, body: str) -> SourceDocument:
    """Документ без явного списка групп не загружается: доступ закрыт по умолчанию."""
    try:
        meta: Any = yaml.safe_load(header)
    except yaml.YAMLError as error:
        raise DocumentError(f"{source_key}: ошибка в заголовке: {error}") from error
    if not isinstance(meta, dict) or not isinstance(meta.get("title"), str):
        raise DocumentError(f"{source_key}: не указан title")
    access = meta.get("access")
    if not isinstance(access, list) or not access or not all(isinstance(g, str) for g in access):
        raise DocumentError(f"{source_key}: access должен быть непустым списком групп")
    return SourceDocument(source_key, meta["title"], frozenset(access), body.strip())


def read_folder(folder: Path) -> list[SourceDocument]:
    documents = []
    for path in sorted(folder.rglob("*")):
        source_key = path.relative_to(folder).as_posix()
        if path.suffix.lower() == ".md":
            documents.append(parse_markdown(source_key, path.read_text(encoding="utf-8")))
        # «~$имя.docx» Word создаёт, пока файл открыт.
        elif path.suffix.lower() in READERS and not path.name.startswith("~$"):
            documents.append(read_file(source_key, path))
    if not documents:
        # Иначе опечатка в пути удалила бы все документы из базы.
        raise DocumentError(f"В папке {folder} нет файлов {', '.join(['.md', *READERS])}")
    return documents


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
    engine: AsyncEngine, embedder: Embedder, sources: list[SourceDocument]
) -> SyncReport:
    """Делает базу копией набора документов: добавляет, обновляет, удаляет лишнее."""
    report = SyncReport()
    async with AsyncSession(engine) as session:
        async with session.begin():
            groups = {group.slug: group.id for group in await session.scalars(select(Group))}
            for source in sources:
                if unknown := source.access - groups.keys():
                    raise DocumentError(
                        f"{source.source_key}: неизвестные группы {sorted(unknown)}"
                    )
            stale = await session.scalars(
                select(Document).where(Document.source_key.not_in([s.source_key for s in sources]))
            )
            for document in stale:
                await session.delete(document)
                report.deleted_documents += 1

        # Права применяются до пересчёта эмбеддингов: если сервис моделей упадёт,
        # отозванный доступ всё равно будет отозван.
        async with session.begin():
            for source in sources:
                document_id = await session.scalar(
                    select(Document.id).where(Document.source_key == source.source_key)
                )
                if document_id is not None:
                    await _sync_groups(session, document_id, source, groups, report)

        for source in sources:
            async with session.begin():
                await _sync_document(session, embedder, source, groups, report)
            report.documents += 1
    return report


async def _sync_groups(
    session: AsyncSession,
    document_id: UUID,
    source: SourceDocument,
    groups: dict[str, UUID],
    report: SyncReport,
) -> None:
    wanted = {groups[slug] for slug in source.access}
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
    report.changed_access.append(source.source_key)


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
        await _sync_groups(session, document.id, source, groups, report)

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
