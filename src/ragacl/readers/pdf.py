"""Текст PDF: в файле есть только строки на страницах, абзацы и пункты собираются заново."""

import re
from collections import Counter
from pathlib import Path

from pypdf import PageObject, PdfReader
from pypdf.errors import DependencyError, PyPdfError

from ragacl.chunking import CLAUSE
from ragacl.readers.errors import DocumentError
from ragacl.readers.headings import mark_sections

PROTECTED = "файл защищён: сохраните копию без пароля"
EDGE_LINES = 2  # столько строк сверху и снизу страницы могут быть колонтитулом
PAGE_NUMBER = re.compile(r"^[-–—\s]*\d+[-–—\s]*$")
CONTENTS_LINE = re.compile(r"(?:\.\s?){4,}\s*\d+$")
SECTION = re.compile(r"^\d+\.\s+[А-ЯЁA-Z]")
LIST_ITEM = re.compile(r"^(?:[а-яёa-z]\)|[•▪●])\s")
DASH_ITEM = re.compile(r"^[–—-]\s")
ITEM_END = re.compile(r"[.!?;:,]$")
SENTENCE_END = re.compile(r"[.!?;:]$")
# После этих слов число в начале строки — ссылка на пункт, а не сам пункт.
REFERENCE = re.compile(
    r"\b(?:п|пп|ст|гл|разд|см|(?:под)?пункт\w*|раздел\w*|стат\w*|глав\w*|№|и|или|в|с|до|от|по)\.?$",
    re.IGNORECASE,
)
WORD = re.compile(r"[^\W\d_]+")


def read_pdf(path: Path) -> str:
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError(PROTECTED)
        pages = [_page_lines(number, page) for number, page in enumerate(reader.pages, start=1)]
    except DependencyError as error:
        raise DocumentError(PROTECTED) from error
    except (PyPdfError, KeyError, ValueError, OSError) as error:
        if isinstance(error, DocumentError):
            raise
        raise DocumentError("файл повреждён или это не PDF") from error
    lines = [line for page in _without_running_titles(pages) for line in page]
    return "\n".join(mark_sections(_join([x for x in lines if not CONTENTS_LINE.search(x)])))


def _page_lines(number: int, page: PageObject) -> list[str]:
    lines = [" ".join(line.split()) for line in page.extract_text().splitlines()]
    lines = [line for line in lines if line]
    if all(PAGE_NUMBER.match(line) for line in lines) and page.images:
        raise DocumentError(f"страница {number} — картинка без текста, её нужно распознать")
    return lines


def _without_running_titles(pages: list[list[str]]) -> list[list[str]]:
    """Убирает колонтитулы: строки у края, которые повторяются на большинстве страниц."""

    def edges(page: list[str]) -> set[int]:
        return {i for i in range(len(page)) if i < EDGE_LINES or i >= len(page) - EDGE_LINES}

    def template(line: str) -> str:
        return re.sub(r"\d+", "#", line)

    seen = Counter(t for page in pages for t in {template(page[i]) for i in edges(page)})
    repeated = {t for t, count in seen.items() if count > 1 and count > len(pages) / 2}
    return [
        [
            line
            for i, line in enumerate(page)
            if i not in edges(page) or not (PAGE_NUMBER.match(line) or template(line) in repeated)
        ]
        for page in pages
    ]


def _join(lines: list[str]) -> list[str]:
    """Собирает абзацы из строк."""
    words = {word.lower() for line in lines for word in WORD.findall(line)}
    blocks: list[str] = []
    last: tuple[int, ...] = ()
    for index, line in enumerate(lines):
        previous = blocks[-1] if blocks else ""
        if number := _clause_number(line, previous, last):
            last = number
            blocks.append(line)
        elif not previous or _is_item(line, previous) or _starts_section(lines, index):
            blocks.append(line)
        else:
            blocks[-1] = _glue(previous, line, words)
    return blocks


def _is_item(line: str, previous: str) -> bool:
    """Тире в начале строки бывает и посреди предложения: «свыше 5 дней / — директор»."""
    dash = DASH_ITEM.match(line) and ITEM_END.search(previous)
    return bool(LIST_ITEM.match(line) or dash)


def _clause_number(line: str, previous: str, last: tuple[int, ...]) -> tuple[int, ...]:
    """Номер, если строка начинает пункт, иначе пусто.

    С числа может начинаться и перенесённая строка: «не позднее пункта / 3.2 настоящего
    положения», «ставка / 1.5 процента». Надёжнее всего следующий номер по порядку.
    Пропуск в нумерации допустим, если прошлое предложение закончено и после номера есть точка.
    """
    match = CLAUSE.match(line)
    if not match or REFERENCE.search(previous):
        return ()
    number = tuple(map(int, match["number"].split(".")))
    if _is_next(number, last):
        return number
    finished = SENTENCE_END.search(previous) and line[match.end("number")] == "."
    return number if finished and number > last else ()


def _is_next(number: tuple[int, ...], last: tuple[int, ...]) -> bool:
    """После 1.2 по порядку идут 1.2.1, 1.3 и 2.1."""
    if not last:
        return set(number[1:]) == {1}
    steps = [(*last, 1)]
    for size in range(1, len(last) + 1):
        step = (*last[: size - 1], last[size - 1] + 1)
        steps += [step, (*step, 1), (*step, 1, 1)]
    return number in steps


def _starts_section(lines: list[str], index: int) -> bool:
    """«2. Сроки» и через строку-другую «2.1»: название раздела бывает длинным."""
    if not SECTION.match(lines[index]):
        return False
    first_clause = re.compile(rf"{lines[index].split('.')[0]}\.1[.\s]")
    return any(first_clause.match(line) for line in lines[index + 1 : index + 4])


def _glue(start: str, end: str, words: set[str]) -> str:
    """Дефис в конце строки — перенос или часть слова, как в «офис-менеджер».

    Он убирается, только если слитное слово есть в этом же документе. Лишний дефис
    в цитате не страшен, а «офисменеджер» искажает текст.
    """
    if start.endswith("\u00ad"):
        return start[:-1] + end
    left, right = WORD.findall(start[-40:]), WORD.match(end)
    if start.endswith("-") and left and right:
        is_word = (left[-1] + right[0]).lower() in words
        return (start[:-1] if is_word else start) + end
    return f"{start} {end}"
