from ragacl.chunking import split_document

BODY = """\
Вводный абзац.

## 1. Общие положения

1.1. Первый пункт.
а) подпункт;
б) ещё подпункт.

1.2. Второй пункт.

## 2. Сроки

Текст без номера.
"""


def test_clauses_become_separate_chunks_with_context() -> None:
    chunks = split_document("Регламент", BODY)

    assert [(c.clause, c.heading) for c in chunks] == [
        (None, "Регламент"),
        ("1.1", "Регламент — 1. Общие положения"),
        ("1.2", "Регламент — 1. Общие положения"),
        (None, "Регламент — 2. Сроки"),
    ]
    assert "б) ещё подпункт." in chunks[1].content
    assert chunks[1].embedding_text.startswith("Регламент — 1. Общие положения\n")


def test_long_clause_is_split_without_losing_text() -> None:
    sentences = [f"Предложение номер {i} о порядке работы." for i in range(60)]
    chunks = split_document("Р", "1.1. " + " ".join(sentences), max_chars=300)

    assert len(chunks) > 1
    assert all(len(c.content) <= 300 and c.clause == "1.1" for c in chunks)
    assert " ".join(c.content for c in chunks) == "1.1. " + " ".join(sentences)


def test_text_without_sentence_breaks_respects_limit() -> None:
    chunks = split_document("Р", "а" * 1000, max_chars=300)

    assert "".join(c.content for c in chunks) == "а" * 1000
    assert all(len(c.content) <= 300 for c in chunks)


def test_amounts_and_dates_do_not_start_a_clause() -> None:
    chunks = split_document("Р", "1.1. Срок указан ниже.\n15 декабря.\n1 500 рублей.")

    assert len(chunks) == 1
