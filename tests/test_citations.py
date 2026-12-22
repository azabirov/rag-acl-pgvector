from dataclasses import replace
from uuid import uuid4

import pytest

from ragacl.answering import ModelCitation, verify_citations
from ragacl.retrieval import Fragment

HEADING = "Бюджет фонда оплаты труда — 1. Бюджет"
CONTENT = "1.1. Фонд оплаты труда на год составляет 84 000 000 рублей."
FRAGMENT = Fragment(1, uuid4(), "Бюджет", "budget.md", "1.1", HEADING, CONTENT, 1.0, 1, 1)


@pytest.mark.parametrize(
    ("quote", "accepted"),
    [
        (CONTENT, True),
        ("фонд оплаты труда на год составляет", True),
        (f"{HEADING}\n{CONTENT}", True),  # так отвечала qwen3.5:4b
        (HEADING, False),
        (f"{HEADING}\nФонд оплаты труда на год составляет 90 000 000 рублей.", False),
        ("Бюджет фонда оплаты труда на год составляет 84 000 000 рублей.", False),
        ("84 000 000", False),
        ("...", False),
        ("Фонд оплаты труда ... 84 000 000 рублей", True),
        ("84 000 000 рублей ... фонд оплаты труда", False),  # другой порядок
        ("Фонд оплаты труда ... 90 000 000 рублей", False),
    ],
)
def test_quote_must_come_from_fragment_text(quote: str, accepted: bool) -> None:
    result = verify_citations([ModelCitation(fragment=1, quote=quote)], [FRAGMENT])
    assert bool(result) is accepted


@pytest.mark.parametrize("number", [0, 2, -1])
def test_unknown_fragment_number_is_ignored(number: int) -> None:
    assert verify_citations([ModelCitation(fragment=number, quote=CONTENT)], [FRAGMENT]) == []


def test_shortened_quote_is_replaced_with_whole_clause() -> None:
    """Иначе пропущенное «не» перевернуло бы смысл цитаты."""
    content = "1.2. На испытательном сроке удалённая работа не предоставляется никому."
    fragment = replace(FRAGMENT, content=content)
    short = ModelCitation(fragment=1, quote="удалённая работа … предоставляется никому")

    assert [c.quote for c in verify_citations([short], [fragment])] == [content]
