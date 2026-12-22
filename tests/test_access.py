"""Главные тесты проекта: чужой документ не должен попасть в выдачу ни одним путём."""

import asyncio
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from conftest import CORPUS
from ragacl.db import UnsafeDatabaseRole, assert_rls_enforced, user_connection
from ragacl.embeddings import HashEmbedder
from ragacl.ingest import read_folder, sync_access
from ragacl.retrieval import HybridRetriever

COMMON = {
    "common/business-trips.md",
    "common/remote-work.md",
    "common/security.md",
    "common/vacation.md",
}
HR = {"hr/grades.md", "hr/dismissal.md"}
FINANCE = {"finance/payment-limits.md"}
SHARED = {"finance/payroll-budget.md"}
VISIBLE = {
    "olga": COMMON,
    "irina": COMMON | HR | SHARED,
    "sergey": COMMON | FINANCE | SHARED,
    "director": COMMON | HR | FINANCE | SHARED,
}


async def visible_sources(engine: AsyncEngine, user_id: UUID) -> set[str]:
    async with user_connection(engine, user_id) as connection:
        return set(await connection.scalars(text("SELECT source_key FROM documents")))


@pytest.mark.parametrize("login", VISIBLE)
async def test_user_sees_only_documents_of_own_groups(
    login: str, users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    assert await visible_sources(app_engine, users[login]) == VISIBLE[login]


@pytest.mark.parametrize("login", VISIBLE)
async def test_chunks_are_protected_without_join(
    login: str,
    users: dict[str, UUID],
    app_engine: AsyncEngine,
    ingest_engine: AsyncEngine,
) -> None:
    """Политика на chunks проверяется отдельно: в поиске её ошибку скрыл бы JOIN с documents."""
    async with ingest_engine.connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id"
                " WHERE d.source_key = ANY (:allowed)"
            ),
            {"allowed": sorted(VISIBLE[login])},
        )
        expected = set(rows.scalars())
    async with user_connection(app_engine, users[login]) as connection:
        assert set(await connection.scalars(text("SELECT id FROM chunks"))) == expected


@pytest.mark.parametrize("exact_search_limit", [0, 5000], ids=["hnsw", "exact"])
@pytest.mark.parametrize("login", VISIBLE)
async def test_search_never_returns_foreign_documents(
    login: str, exact_search_limit: int, users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    """Запросом служит точный текст каждого пункта: лучшее совпадение из возможных."""
    retriever = HybridRetriever(app_engine, HashEmbedder(), exact_search_limit=exact_search_limit)
    for document in read_folder(CORPUS):
        fragments = await retriever.search(users[login], document.body[:900], limit=100)
        assert {f.source_key for f in fragments} <= VISIBLE[login]


async def test_connection_does_not_keep_previous_user(
    users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    assert await visible_sources(app_engine, users["director"]) == VISIBLE["director"]
    async with app_engine.connect() as connection:
        assert await connection.scalar(text("SELECT count(*) FROM documents")) == 0
        assert await connection.scalar(text("SELECT count(*) FROM chunks")) == 0


async def test_parallel_requests_do_not_mix_users(
    users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    logins = list(VISIBLE) * 10
    results = await asyncio.gather(*(visible_sources(app_engine, users[login]) for login in logins))
    assert results == [VISIBLE[login] for login in logins]


async def test_unknown_user_sees_nothing(users: dict[str, UUID], app_engine: AsyncEngine) -> None:
    assert await visible_sources(app_engine, uuid4()) == set()


async def test_revoked_access_works_immediately(
    users: dict[str, UUID], app_engine: AsyncEngine, ingest_engine: AsyncEngine
) -> None:
    # irina выходит из hr, sergey уволен
    await sync_access(
        ingest_engine, {"olga": ["employees"], "irina": ["employees"], "director": ["hr"]}
    )
    assert await visible_sources(app_engine, users["irina"]) == COMMON
    assert await visible_sources(app_engine, users["sergey"]) == set()


async def test_inactive_user_sees_nothing_even_with_groups(
    users: dict[str, UUID], app_engine: AsyncEngine, ingest_engine: AsyncEngine
) -> None:
    async with ingest_engine.begin() as connection:
        await connection.execute(text("UPDATE users SET is_active = false WHERE login = 'irina'"))
    assert await visible_sources(app_engine, users["irina"]) == set()


@pytest.mark.parametrize(
    "statement",
    [
        "SELECT * FROM users",
        "SELECT * FROM document_groups",
        "UPDATE documents SET title = 'x'",
        "DELETE FROM chunks",
        "ALTER TABLE chunks DISABLE ROW LEVEL SECURITY",
        "SET ROLE ragacl_ingest",
    ],
)
async def test_api_role_has_no_extra_privileges(
    statement: str, users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    with pytest.raises(DBAPIError, match=r"permission denied|must be owner"):
        async with user_connection(app_engine, users["director"]) as connection:
            await connection.execute(text(statement))


async def test_startup_check_accepts_api_role(app_engine: AsyncEngine) -> None:
    await assert_rls_enforced(app_engine)


async def test_startup_check_rejects_superuser(admin_engine: AsyncEngine) -> None:
    with pytest.raises(UnsafeDatabaseRole):
        await assert_rls_enforced(admin_engine)


async def test_table_owner_without_superuser_is_also_restricted(
    users: dict[str, UUID], admin_engine: AsyncEngine
) -> None:
    """Проверяет FORCE ROW LEVEL SECURITY: без него владелец видит все строки."""
    async with admin_engine.connect() as connection:
        await connection.execute(text("CREATE ROLE temp_owner"))
        await connection.execute(text("GRANT CREATE, USAGE ON SCHEMA public TO temp_owner"))
        await connection.execute(text("ALTER TABLE documents OWNER TO temp_owner"))
        await connection.execute(text("SET LOCAL ROLE temp_owner"))
        assert await connection.scalar(text("SELECT count(*) FROM documents")) == 0
        await connection.rollback()
