"""Качество поиска и ответов на вопросах из questions.yaml.

Поиск измеряется без моделей: векторы bge-m3 сохранены в vectors.bin.

    uv run python benchmarks/quality.py                 # поиск, все вопросы
    uv run python benchmarks/quality.py --split dev     # половина для настройки
    uv run python benchmarks/quality.py --answers       # ещё и ответы, нужна Ollama
    uv run python benchmarks/quality.py --refresh       # досчитать векторы после правок текста
    uv run python benchmarks/quality.py --check         # ошибка, если поиск стал хуже порога
"""

import argparse
import asyncio
import re
import struct
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import yaml
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from database import ROOT, as_role, temporary_database
from ragacl.answering import Answer, AnswerService
from ragacl.config import EMBEDDING_DIM, Settings
from ragacl.embeddings import Embedder, build_embedder, embedding_client
from ragacl.ingest import read_folder, sync_access, sync_documents
from ragacl.llm import OpenAICompatibleLLM, llm_client
from ragacl.models import User
from ragacl.retrieval import Fragment, HybridRetriever

CORPUS = ROOT / "corpus"
QUESTIONS = Path(__file__).parent / "questions.yaml"
VECTORS = Path(__file__).parent / "vectors.bin"
SHOWN = 6  # столько фрагментов видит языковая модель

# Пороги для CI: гибридный поиск на всех вопросах. Чуть ниже измеренных значений.
MIN_RECALL_SHOWN = 0.97
MIN_MRR = 0.88


@dataclass(frozen=True)
class Question:
    kind: str
    split: str
    user: str
    text: str
    clauses: frozenset[str] = frozenset()
    fact: tuple[str, ...] = ()

    @property
    def answerable(self) -> bool:
        return self.kind in ("direct", "paraphrase", "codes")


def load_questions(split: str) -> list[Question]:
    raw = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))
    questions = [
        Question(
            kind,
            "test" if number % 2 else "dev",
            item["user"],
            item["question"],
            frozenset(item.get("clauses", [])),
            tuple(item.get("fact", [])),
        )
        for kind, items in raw.items()
        for number, item in enumerate(items)
    ]
    return [q for q in questions if split in ("all", q.split)]


class StoredEmbedder:
    """Векторы из файла. Числа хранятся с половинной точностью, чтобы файл был меньше."""

    RECORD = struct.Struct(f"<16s{EMBEDDING_DIM}e")

    def __init__(self, model: str, source: Embedder | None) -> None:
        self.model = model
        self._source = source
        data = VECTORS.read_bytes() if VECTORS.exists() else b""
        self._vectors = {key: list(v) for key, *v in self.RECORD.iter_unpack(data)}
        self._used: set[bytes] = set()

    def _key(self, value: str) -> bytes:
        return sha256(f"{self.model}\0{value}".encode()).digest()[:16]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in texts if self._key(t) not in self._vectors]
        if missing:
            if self._source is None:
                sys.exit(f"Нет вектора для «{missing[0][:60]}». Запустите с --refresh.")
            for value, vector in zip(missing, await self._source.embed(missing), strict=True):
                record = self.RECORD.pack(self._key(value), *vector)
                self._vectors[self._key(value)] = list(self.RECORD.unpack(record)[1:])
        self._used |= {self._key(t) for t in texts}
        return [self._vectors[self._key(t)] for t in texts]

    def save(self) -> None:
        records = (self.RECORD.pack(key, *self._vectors[key]) for key in sorted(self._used))
        VECTORS.write_bytes(b"".join(records))


def clause_id(fragment: Fragment) -> str:
    return f"{fragment.source_key.removesuffix('.md')} {fragment.clause}"


def by_words(fragments: list[Fragment]) -> list[Fragment]:
    found = [f for f in fragments if f.lexical_place]
    return sorted(found, key=lambda f: f.lexical_place or 0)


def by_vectors(fragments: list[Fragment]) -> list[Fragment]:
    found = [f for f in fragments if f.semantic_place]
    return sorted(found, key=lambda f: f.semantic_place or 0)


def with_equal_weights(fragments: list[Fragment]) -> list[Fragment]:
    """Обычный RRF из руководств: k = 60 и одинаковые веса. Нужен для сравнения."""

    def score(f: Fragment) -> float:
        return sum(1 / (60 + place) for place in (f.semantic_place, f.lexical_place) if place)

    return sorted(fragments, key=lambda f: (-score(f), f.id))


METHODS: dict[str, Callable[[list[Fragment]], list[Fragment]]] = {
    "слова": by_words,
    "векторы": by_vectors,
    "гибрид 1:1": with_equal_weights,
    "гибрид": lambda fragments: fragments,
}


def first_place(question: Question, ranked: list[Fragment]) -> int | None:
    places = (n for n, f in enumerate(ranked, start=1) if clause_id(f) in question.clauses)
    return next(places, None)


def recall(places: list[int | None], k: int) -> float:
    return sum(1 for p in places if p and p <= k) / len(places)


def mrr(places: list[int | None], k: int = 10) -> float:
    return sum(1 / p for p in places if p and p <= k) / len(places)


def report_search(
    questions: list[Question], found: dict[Question, list[Fragment]]
) -> tuple[float, float]:
    print(
        "| Вопросы | Поиск | Recall@1 | Recall@3 | Recall@6 | MRR@10 |\n|---|---|---|---|---|---|"
    )
    result = (0.0, 0.0)
    for name, kinds in (
        ("близкие к тексту", {"direct"}),
        ("другими словами", {"paraphrase"}),
        ("коды и номера", {"codes"}),
        ("все", {"direct", "paraphrase", "codes"}),
    ):
        chosen = [q for q in questions if q.kind in kinds]
        for method, rank in METHODS.items():
            places = [first_place(q, rank(found[q])) for q in chosen]
            result = (recall(places, SHOWN), mrr(places))
            row = [recall(places, 1), recall(places, 3), *result]
            print(f"| {name} ({len(chosen)}) | {method} | {' | '.join(f'{v:.2f}' for v in row)} |")
    for q in questions:
        place = first_place(q, found[q])
        if q.answerable and (place is None or place > SHOWN):
            others = [first_place(q, rank(found[q])) for rank in (by_words, by_vectors)]
            print(f"  не в первых {SHOWN}: {q.text} (слова, векторы, гибрид: {others}, {place})")
    return result


def has_fact(answer: str, variants: tuple[str, ...]) -> bool:
    def normalize(value: str) -> str:
        return re.sub(r"(?<=\d)\s+(?=\d)", "", value.lower().replace("ё", "е"))

    # Числа ищутся целиком, чтобы «3» не нашлось внутри «30».
    return any(
        re.search(
            rf"(?<!\d){re.escape(normalize(v))}(?!\d)" if v[0].isdigit() else re.escape(v),
            normalize(answer),
        )
        for v in variants
    )


def problem(question: Question, answer: Answer) -> str | None:
    if not question.answerable:
        return "ответ вместо отказа" if answer.found else None
    if not answer.found:
        return "отказ вместо ответа"
    if not question.clauses & {clause_id(c.fragment) for c in answer.citations}:
        return "ссылка не на тот пункт"
    return None if has_fact(answer.text, question.fact) else "нет нужного факта"


async def report_answers(
    questions: list[Question], users: dict[str, UUID], retriever: HybridRetriever
) -> None:
    settings = Settings()
    totals: defaultdict[str, list[bool]] = defaultdict(list)
    seconds = []
    async with llm_client(settings) as client:
        llm = OpenAICompatibleLLM(client, settings.llm_model, settings.llm_reasoning_effort)
        service = AnswerService(retriever, llm, SHOWN)
        await service.answer(users[questions[0].user], questions[0].text)  # прогрев
        for question in questions:
            start = time.perf_counter()
            answer = await service.answer(users[question.user], question.text)
            seconds.append(time.perf_counter() - start)
            error = problem(question, answer)
            totals[question.kind].append(error is None)
            if error:
                clauses = ", ".join(clause_id(c.fragment) for c in answer.citations)
                print(f"  {error} [{question.kind}] {question.user}: {question.text}")
                print(f"      {answer.text} [{clauses}]")
    print(f"\n| Вопросы | Верно |  |\n|---|---|---|  модель {settings.llm_model}")
    for kind, results in totals.items():
        print(f"| {kind} | {sum(results)} из {len(results)} | {sum(results) / len(results):.0%} |")
    print(f"Медиана времени ответа: {sorted(seconds)[len(seconds) // 2]:.1f} с")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--kind", action="append", help="только этот раздел вопросов")
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()

    questions = load_questions(options.split)
    access = yaml.safe_load((CORPUS / "access.yaml").read_text(encoding="utf-8"))["users"]
    sources = read_folder(CORPUS)
    allowed = {
        login: {s.source_key for s in sources if s.access & set(groups)}
        for login, groups in access.items()
    }
    settings = Settings()
    async with (
        embedding_client(settings) as client,
        # Своё имя базы для каждой половины: их можно считать одновременно.
        temporary_database(f"ragacl_quality_{options.split}") as url,
    ):
        source = build_embedder(settings, client) if options.refresh else None
        embedder = StoredEmbedder(settings.embedding_model, source)
        ingest = create_async_engine(as_role(url, "ragacl_ingest"))
        await sync_access(ingest, access)
        await sync_documents(ingest, embedder, sources)
        async with AsyncSession(ingest) as session:
            users = {user.login: user.id for user in await session.scalars(select(User))}
        await ingest.dispose()

        engine = create_async_engine(as_role(url, "ragacl_app"))
        retriever = HybridRetriever(
            engine,
            embedder,
            settings.search_candidates,
            settings.rrf_k,
            settings.lexical_weight,
        )
        found = {
            q: await retriever.search(users[q.user], q.text, 2 * settings.search_candidates)
            for q in questions
        }
        leaks = [q for q in questions if {f.source_key for f in found[q]} - allowed[q.user]]
        print(f"Документов {len(sources)}, вопросов {len(questions)}, утечек {len(leaks)}\n")
        recall_shown, mean_rank = report_search(questions, found)
        if options.refresh:
            embedder.save()
        if options.answers:
            print()
            chosen = [q for q in questions if not options.kind or q.kind in options.kind]
            await report_answers(chosen, users, retriever)
        await engine.dispose()

    if leaks:
        print("ОШИБКА: в выдаче закрытые документы")
        return 1
    if options.check and (recall_shown < MIN_RECALL_SHOWN or mean_rank < MIN_MRR):
        print(f"ОШИБКА: поиск хуже порога Recall@6 {MIN_RECALL_SHOWN}, MRR {MIN_MRR}")
        return 1
    return 0


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.exit(asyncio.run(main()))
