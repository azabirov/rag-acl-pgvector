"""Нарезка регламентов по пунктам.

Пункт («4.2. ...») берётся целиком: так цитата указывает на конкретную норму,
а не на случайные 500 символов. Режутся только слишком длинные пункты.
"""

import re
from dataclasses import dataclass
from hashlib import sha256

HEADING = re.compile(r"^#{1,6}\s+(?P<title>.+?)\s*#*$")
CLAUSE = re.compile(r"^(?P<number>\d+(?:\.\d+)+)\.?\s+(?=\S)")
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    clause: str | None
    heading: str
    content: str

    @property
    def embedding_text(self) -> str:
        """Заголовок даёт контекст пункту вида «Срок составляет 3 дня»."""
        return f"{self.heading}\n{self.content}"

    @property
    def content_hash(self) -> str:
        return sha256(f"{self.clause}\0{self.embedding_text}".encode()).hexdigest()


def split_document(title: str, body: str, max_chars: int = 1500) -> list[ChunkDraft]:
    chunks: list[ChunkDraft] = []
    heading = title
    clause: str | None = None
    lines: list[str] = []

    def flush() -> None:
        content = "\n".join(lines).strip()
        if content:
            chunks.extend(ChunkDraft(clause, heading, p) for p in _split_long(content, max_chars))
        lines.clear()

    for line in body.splitlines():
        if match := HEADING.match(line):
            flush()
            heading, clause = f"{title} — {match['title']}", None
        elif match := CLAUSE.match(line):
            flush()
            clause = match["number"]
            lines.append(line.rstrip())
        else:
            lines.append(line.rstrip())
    flush()
    return chunks


def _split_long(content: str, max_chars: int) -> list[str]:
    if len(content) <= max_chars:
        return [content]
    parts: list[str] = []
    current = ""
    for sentence in SENTENCE_END.split(content):
        # Предложение длиннее лимита режется жёстко, иначе модель эмбеддингов
        # молча отбросит хвост.
        for start in range(0, len(sentence), max_chars):
            piece = sentence[start : start + max_chars]
            if current and len(current) + 1 + len(piece) > max_chars:
                parts.append(current)
                current = piece
            else:
                current = f"{current} {piece}" if current else piece
    if current:
        parts.append(current)
    return parts
