"""Номера, которые Word расставляет автоматически.

В файле их нет: у абзаца записаны только список и уровень, а «1.2.» Word вычисляет
при показе. Без этих номеров нельзя сослаться на пункт.
"""

from typing import Any

from docx.document import Document
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml.ns import qn

RUSSIAN = "абвгдежзиклмнопрстуфхцчшщыэюя"  # Word пропускает ё, й, ъ, ь
LATIN = "abcdefghijklmnopqrstuvwxyz"
ROMAN = [
    (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"),
    (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
]  # fmt: skip


class Numbering:
    """Помнит счётчики, поэтому абзацы нужно передавать по порядку."""

    def __init__(self, document: Document) -> None:
        self._lists: dict[str, Any] = {}
        self._levels: dict[str, dict[int, Any]] = {}
        self._counters: dict[str, dict[int, int]] = {}
        self._started: set[tuple[str, int]] = set()
        # Свойство numbering_part падает, если в файле нет ни одного списка.
        for relation in document.part.rels.values():
            if relation.reltype == RELATIONSHIP_TYPE.NUMBERING:
                root: Any = relation.target_part
                self._read(root.element)

    def _read(self, root: Any) -> None:
        by_style = {}
        abstract = list(root.iterchildren(qn("w:abstractNum")))
        for item in abstract:
            if style := child_value(item, "w:styleLink"):
                by_style[style] = item
        for item in abstract:
            source = by_style.get(child_value(item, "w:numStyleLink"), item)
            self._levels[item.get(qn("w:abstractNumId"))] = {
                int(level.get(qn("w:ilvl"))): level for level in source.iterchildren(qn("w:lvl"))
            }
        for item in root.iterchildren(qn("w:num")):
            self._lists[item.get(qn("w:numId"))] = item

    def label(self, paragraph: Any, styles: list[Any]) -> str:
        """Номер или маркер абзаца. Пустая строка, если абзац не в списке."""
        list_id, level = self._place(paragraph, styles)
        if list_id not in self._lists:
            return ""
        item = self._lists[list_id]
        abstract_id = child_value(item, "w:abstractNumId")
        levels = dict(self._levels.get(abstract_id, {}))
        restart = None
        for override in item.iterchildren(qn("w:lvlOverride")):
            number = int(override.get(qn("w:ilvl")))
            if (own := override.find(qn("w:lvl"))) is not None:
                levels[number] = own
            if number == level and (start := child_value(override, "w:startOverride")):
                restart = int(start)
        if level not in levels:
            return ""

        # Разные списки с общим описанием продолжают один счёт, если не указано иное.
        counters = self._counters.setdefault(abstract_id, {})
        if restart is not None and (list_id, level) not in self._started:
            counters[level] = restart
        elif level in counters:
            counters[level] += 1
        else:
            counters[level] = _start(levels[level])
        self._started.add((list_id, level))
        for deeper in [number for number in counters if number > level]:
            del counters[deeper]
        for upper in range(level):
            counters.setdefault(upper, _start(levels.get(upper)))
        return _render(levels, level, counters)

    def _place(self, paragraph: Any, styles: list[Any]) -> tuple[str, int]:
        """Список и уровень: свои у абзаца, иначе от ближайшего стиля."""
        list_id = level = ""
        for owner in [paragraph, *styles]:
            properties = owner.find(qn("w:pPr"))
            numbering = properties.find(qn("w:numPr")) if properties is not None else None
            if numbering is None:
                continue
            level = level or child_value(numbering, "w:ilvl")
            if list_id := child_value(numbering, "w:numId"):
                level = level or self._level_of_style(list_id, owner.get(qn("w:styleId")))
                break
        return list_id, int(level or 0)

    def _level_of_style(self, list_id: str, style_id: str | None) -> str:
        """Для стиля уровень часто записан не в нём самом, а в описании списка."""
        abstract_id = child_value(self._lists.get(list_id), "w:abstractNumId")
        for number, level in self._levels.get(abstract_id, {}).items():
            if style_id and child_value(level, "w:pStyle") == style_id:
                return str(number)
        return ""


def _render(levels: dict[int, Any], level: int, counters: dict[int, int]) -> str:
    if child_value(levels[level], "w:numFmt") == "bullet":
        return "—"
    label = child_value(levels[level], "w:lvlText")
    only_digits = levels[level].find(qn("w:isLgl")) is not None
    for number in range(level + 1):
        kind = "decimal" if only_digits else child_value(levels.get(number), "w:numFmt")
        label = label.replace(f"%{number + 1}", _format(counters[number], kind))
    return label.strip()


def _format(number: int, kind: str) -> str:
    if kind == "none":
        return ""
    if kind == "decimalZero":
        return f"{number:02}"
    if kind in ("lowerRoman", "upperRoman"):
        text = ""
        for value, letters in ROMAN:
            text += letters * (number // value)
            number %= value
    elif kind in ("russianLower", "russianUpper", "lowerLetter", "upperLetter"):
        alphabet = RUSSIAN if kind.startswith("russian") else LATIN
        # После последней буквы Word удваивает их: аа, бб.
        text = alphabet[(number - 1) % len(alphabet)] * ((number - 1) // len(alphabet) + 1)
    else:
        return str(number)
    return text.upper() if kind.startswith("upper") or kind.endswith("Upper") else text


def _start(level: Any) -> int:
    return int(child_value(level, "w:start") or 1)


def child_value(node: Any, name: str) -> str:
    child = node.find(qn(name)) if node is not None else None
    return "" if child is None else str(child.get(qn("w:val"), ""))
