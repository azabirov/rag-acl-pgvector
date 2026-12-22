from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ragacl.db import user_connection
from ragacl.embeddings import Embedder

# Фильтра по правам в запросе нет намеренно: строки отсекает RLS, поэтому
# забыть условие в новом запросе невозможно.
#
# Reciprocal Rank Fusion складывает места, а не оценки: косинусное расстояние
# и ts_rank измеряются в разных шкалах, и сводить их к одной ненадёжно.
# Слова весят меньше векторов: при равных весах случайные совпадения слов вытесняли
# верные пункты. Веса подобраны измерением, см. docs/decisions.md.
HYBRID_SEARCH = """
    WITH semantic AS (
        SELECT id, row_number() OVER (ORDER BY distance, id) AS place
        FROM (
            SELECT id, embedding <=> CAST(:embedding AS vector) AS distance
            FROM chunks
            WHERE embedding_model = :model /*scope*/
            ORDER BY embedding <=> CAST(:embedding AS vector)
            LIMIT :candidates
        ) nearest
    ),
    lexical AS (
        SELECT id, row_number() OVER (ORDER BY score DESC, id) AS place
        FROM (
            SELECT id, ts_rank(tsv, query, 1) AS score
            FROM chunks, any_word_tsquery(:question) AS query
            WHERE tsv @@ query /*scope*/
            ORDER BY score DESC, id
            LIMIT :candidates
        ) matched
    ),
    fused AS (
        SELECT id,
               semantic.place AS semantic_place,
               lexical.place AS lexical_place,
               coalesce(1.0 / (:rrf_k + semantic.place), 0)
             + coalesce(CAST(:lexical_weight AS numeric) / (:rrf_k + lexical.place), 0) AS score
        FROM semantic FULL JOIN lexical USING (id)
    ),
    best AS (
        SELECT * FROM fused ORDER BY score DESC, id LIMIT :limit
    )
    SELECT c.id, c.document_id, d.title, d.source_key, c.clause, c.heading, c.content,
           f.score, f.semantic_place, f.lexical_place
    FROM best f
    JOIN chunks c ON c.id = f.id
    JOIN documents d ON d.id = c.document_id
    ORDER BY f.score DESC, c.id
"""

# Для узкого доступа добавляется то же условие, что и в политике, но в форме,
# которая идёт по индексу chunks_document_id_idx. На права оно не влияет.
OWN_DOCUMENTS = "document_id = ANY (ARRAY(SELECT visible_document_ids()))"
EXACT_SEARCH = text(HYBRID_SEARCH.replace("/*scope*/", f"AND {OWN_DOCUMENTS}"))
INDEX_SEARCH = text(HYBRID_SEARCH.replace("/*scope*/", ""))
COUNT_VISIBLE = text(
    f"SELECT count(*) FROM (SELECT FROM chunks WHERE {OWN_DOCUMENTS} LIMIT :limit) visible"  # noqa: S608
)
# Векторы лежат в TOAST, и планировщик не учитывает стоимость их чтения: полный
# перебор кажется ему дешёвым. Стратегию выбирает search(), поэтому последовательное
# чтение отключено до конца транзакции. Где индекса нет, PostgreSQL всё равно его возьмёт.
# JIT на таких запросах компилируется дольше, чем выполняется сам поиск.
# iterative_scan в pgvector 1.0 включён по умолчанию, в 0.8 — нет.
INDEX_SETTINGS = text(
    """
    SELECT set_config('enable_seqscan', 'off', true),
           set_config('jit', 'off', true),
           set_config('hnsw.iterative_scan', 'strict_order', true),
           set_config('hnsw.ef_search', :ef_search, true)
    """
)


@dataclass(frozen=True, slots=True)
class Fragment:
    id: int
    document_id: UUID
    title: str
    source_key: str
    clause: str | None
    heading: str
    content: str
    score: float
    semantic_place: int | None
    lexical_place: int | None


class HybridRetriever:
    def __init__(
        self,
        engine: AsyncEngine,
        embedder: Embedder,
        candidates: int = 40,
        rrf_k: int = 10,
        lexical_weight: float = 0.3,
        exact_search_limit: int = 5000,
        ef_search: int = 100,
    ) -> None:
        self._engine = engine
        self._embedder = embedder
        self._candidates = candidates
        self._rrf_k = rrf_k
        self._lexical_weight = lexical_weight
        self._exact_search_limit = exact_search_limit
        self._ef_search = max(ef_search, candidates)

    async def search(self, user_id: UUID, question: str, limit: int) -> list[Fragment]:
        # Вектор считается до открытия транзакции, чтобы не держать соединение
        # с БД, пока отвечает модель.
        [embedding] = await self._embedder.embed([question])
        async with user_connection(self._engine, user_id) as connection:
            # Мало доступных фрагментов: точный перебор быстрее, и он ничего не теряет.
            # Много: приближённый поиск по HNSW.
            visible = await connection.scalar(
                COUNT_VISIBLE, {"limit": self._exact_search_limit + 1}
            )
            exact = (visible or 0) <= self._exact_search_limit
            await connection.execute(INDEX_SETTINGS, {"ef_search": str(self._ef_search)})
            rows = await connection.execute(
                EXACT_SEARCH if exact else INDEX_SEARCH,
                {
                    "embedding": "[" + ",".join(map(repr, embedding)) + "]",
                    "model": self._embedder.model,
                    "question": question,
                    "candidates": self._candidates,
                    "rrf_k": self._rrf_k,
                    "lexical_weight": self._lexical_weight,
                    "limit": limit,
                },
            )
            return [
                Fragment(**{**row, "score": float(row["score"])}) for row in rows.mappings().all()
            ]
