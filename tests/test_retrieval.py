"""Механика поиска. Качество здесь не измеряется: векторы в тестах ненастоящие."""

from uuid import UUID

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ragacl.db import user_connection
from ragacl.embeddings import HashEmbedder
from ragacl.retrieval import EXACT_SEARCH, INDEX_SEARCH, INDEX_SETTINGS, HybridRetriever


@pytest.mark.parametrize(
    ("question", "source", "clause"),
    [
        ("Какой размер суточных за границей?", "common/business-trips.md", "2.1"),
        ("За сколько дней подать заявку на перенос отпуска?", "common/vacation.md", "2.2"),
        ("Какой длины должен быть пароль?", "common/security.md", "1.1"),
    ],
)
async def test_finds_expected_clause(
    question: str, source: str, clause: str, users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    fragments = await HybridRetriever(app_engine, HashEmbedder()).search(
        users["olga"], question, limit=3
    )
    assert (source, clause) in [(f.source_key, f.clause) for f in fragments]


async def test_both_strategies_agree_on_small_corpus(
    users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    results = [
        await HybridRetriever(app_engine, HashEmbedder(), exact_search_limit=limit).search(
            users["director"], "Кто согласует срочный платёж?", limit=10
        )
        for limit in (0, 5000)
    ]
    assert results[0] == results[1]
    assert results[0][0].source_key == "finance/payment-limits.md"


async def test_score_is_weighted_sum_of_reciprocal_places(
    users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    fragments = await HybridRetriever(
        app_engine, HashEmbedder(), rrf_k=60, lexical_weight=0.5
    ).search(users["olga"], "суточные в командировке", limit=20)
    for fragment in fragments:
        semantic, lexical = fragment.semantic_place, fragment.lexical_place
        expected = (1 / (60 + semantic) if semantic else 0) + (
            0.5 / (60 + lexical) if lexical else 0
        )
        assert fragment.score == pytest.approx(expected)
    assert [f.score for f in fragments] == sorted((f.score for f in fragments), reverse=True)
    assert any(f.semantic_place and f.lexical_place for f in fragments)


@pytest.mark.parametrize("question", ["???", "и в на", "' | ! & \\ :* <->", "%_\0".strip("\0")])
async def test_unusual_questions_do_not_break_sql(
    question: str, users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    fragments = await HybridRetriever(app_engine, HashEmbedder()).search(
        users["olga"], question, limit=5
    )
    assert all(f.lexical_place is None for f in fragments)


async def test_vectors_of_another_model_are_ignored(
    users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    embedder = HashEmbedder()
    embedder.model = "another-model"
    fragments = await HybridRetriever(app_engine, embedder).search(users["olga"], "пароль", limit=5)
    assert fragments
    assert all(f.semantic_place is None for f in fragments)


async def test_russian_word_forms_match(app_engine: AsyncEngine) -> None:
    async with app_engine.connect() as connection:
        assert await connection.scalar(
            text(
                "SELECT to_tsvector('russian', 'компенсация за отпуска')"
                " @@ any_word_tsquery('отпуском')"
            )
        )


async def test_wide_access_uses_hnsw_under_rls(
    users: dict[str, UUID], app_engine: AsyncEngine
) -> None:
    """Форма политики RLS легко лишает запрос векторного индекса, и это видно только в плане."""
    parameters = {
        "embedding": str((await HashEmbedder().embed(["отпуск"]))[0]),
        "model": HashEmbedder.model,
        "question": "отпуск",
        "candidates": 10,
        "rrf_k": 60,
        "lexical_weight": 0.3,
        "limit": 5,
    }
    plans = []
    for query in (INDEX_SEARCH, EXACT_SEARCH):
        async with user_connection(app_engine, users["olga"]) as connection:
            await connection.execute(INDEX_SETTINGS, {"ef_search": "100"})
            rows = await connection.scalars(text(f"EXPLAIN {query.text}"), parameters)
            plans.append("\n".join(rows))
    assert "chunks_embedding_idx" in plans[0]
    assert "chunks_document_id_idx" in plans[1]
