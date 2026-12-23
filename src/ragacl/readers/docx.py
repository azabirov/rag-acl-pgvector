"""Текст файла Word: разделы, пункты, таблицы.

XML обходится напрямую: Paragraph.text из python-docx пропускает элементы управления
содержимым и ничего не знает о номерах, которые Word расставляет сам.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import docx
from docx.document import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.ns import qn
from lxml.etree import XMLSyntaxError

from ragacl.chunking import CLAUSE
from ragacl.readers.errors import DocumentError
from ragacl.readers.headings import mark_sections
from ragacl.readers.numbering import Numbering, child_value

FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
REVISIONS = [qn(f"w:{name}") for name in ("ins", "del", "moveFrom", "moveTo")]
SYMBOLS = {
    qn("w:tab"): " ",
    qn("w:br"): "\n",
    qn("w:cr"): "\n",
    qn("w:noBreakHyphen"): "-",
}


def read_docx(path: Path) -> str:
    try:
        document = docx.Document(str(path))
    except (BadZipFile, KeyError, ValueError, PackageNotFoundError, XMLSyntaxError) as error:
        raise DocumentError("файл повреждён, защищён паролем или это не .docx") from error
    if next(document.element.body.iter(*REVISIONS), None) is not None:
        # Какая редакция действует, решает владелец документа, а не загрузчик.
        raise DocumentError("в файле есть исправления: примите или отклоните их в Word")
    reader = _Reader(document)
    return "\n".join(mark_sections(list(reader.lines(document.element.body))))


class _Reader:
    def __init__(self, document: Document) -> None:
        self._numbering = Numbering(document)
        self._styles = {
            style.get(qn("w:styleId")): style
            for style in document.styles.element.iterchildren(qn("w:style"))
        }

    def lines(self, parent: Any) -> Iterator[str]:
        for node in parent:
            if node.tag == qn("w:p"):
                yield from self._paragraph(node)
            elif node.tag == qn("w:tbl"):
                for row in _own(node, "w:tr"):
                    yield self._row(row)
            elif node.tag == qn("w:sdt") and not _is_contents(node):
                yield from self.lines(node.find(qn("w:sdtContent")))

    def _row(self, row: Any) -> str:
        """Черта в начале не даёт принять число из первой ячейки за номер пункта."""
        cells = (" ".join(self.lines(cell)) for cell in _own(row, "w:tc"))
        return "| " + " | ".join(cell for cell in cells if cell)

    def _paragraph(self, node: Any) -> Iterator[str]:
        styles = list(self._style_chain(node))
        names = [child_value(style, "w:name").lower() for style in styles]
        if any(name.startswith("toc ") for name in names):
            return
        # Счёт идёт и по пустым абзацам: Word их тоже нумерует.
        label = self._numbering.label(node, styles)
        lines = [" ".join(line.split()) for line in _text(node).split("\n")]
        first, *rest = [line for line in lines if line] or [""]
        if not first:
            return
        first = f"{label} {first}".strip()
        # Пункт, оформленный стилем заголовка, остаётся пунктом: на него нужна ссылка.
        heading = any(name.startswith("heading ") for name in names)
        yield f"## {first}" if heading and not CLAUSE.match(first) else first
        yield from rest

    def _style_chain(self, paragraph: Any) -> Iterator[Any]:
        """Стиль абзаца и все стили, на которых он основан."""
        style_id = child_value(paragraph.find(qn("w:pPr")), "w:pStyle")
        seen = set()
        while style_id in self._styles and style_id not in seen:
            seen.add(style_id)
            yield self._styles[style_id]
            style_id = child_value(self._styles[style_id], "w:basedOn")


def _own(node: Any, name: str) -> Iterator[Any]:
    """Строки таблицы или ячейки строки без тех, что принадлежат вложенной таблице."""
    for child in node.iter(qn(name)):
        if next(child.iterancestors(node.tag)) is node:
            yield child


def _is_contents(node: Any) -> bool:
    """Автоматическое оглавление повторяет названия и номера пунктов."""
    return any(
        "Contents" in gallery.get(qn("w:val"), "") for gallery in node.iter(qn("w:docPartGallery"))
    )


def _text(node: Any) -> str:
    parts = []
    for child in node:
        if child.tag == qn("w:t"):
            parts.append(child.text or "")
        elif child.tag in SYMBOLS:
            parts.append(SYMBOLS[child.tag])
        elif child.tag == qn("w:p"):  # абзац внутри надписи
            parts.append(f"\n{_text(child)}\n")
        elif child.tag not in (FALLBACK, qn("w:pPr")) and not _is_hidden(child):
            parts.append(_text(child))
    return "".join(parts)


def _is_hidden(node: Any) -> bool:
    properties = node.find(qn("w:rPr"))
    vanish = properties.find(qn("w:vanish")) if properties is not None else None
    return vanish is not None and vanish.get(qn("w:val"), "1") not in ("0", "false")
