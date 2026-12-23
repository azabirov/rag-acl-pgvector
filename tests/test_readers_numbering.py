"""Номера сверяются с теми, что показывает сам Word."""

from pathlib import Path

import docx
import pytest
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from ragacl.readers.docx import read_docx
from ragacl.readers.numbering import _format

FILES = Path(__file__).parent / "files"


def test_numbers_match_real_word_file() -> None:
    """Файл сохранён в Word, ожидаемые номера взяты из его ListFormat.ListString."""
    assert read_docx(FILES / "numbering.docx").splitlines() == [
        "Numbering",
        "## 1. Alpha",
        "1.1. First",
        "1.2. Second",
        "а) item",
        "б) item",
        "1.3. Third",
        "1.3.1. Deep",
        "## 2. Beta",
        "2.1. First",
        "plain",
        "2.2. Next",
    ]


def save_list(folder: Path, numbering: str, paragraphs: list[tuple[str, int]]) -> Path:
    document = docx.Document()
    root = document.part.numbering_part.element
    for child in list(root):
        root.remove(child)
    for child in parse_xml(f"<w:numbering {nsdecls('w')}>{numbering}</w:numbering>"):
        root.append(child)
    for number, (list_id, level) in enumerate(paragraphs):
        properties = document.add_paragraph(f"t{number}")._p.get_or_add_pPr()
        properties.append(
            parse_xml(
                f"<w:numPr {nsdecls('w')}><w:ilvl w:val='{level}'/>"
                f"<w:numId w:val='{list_id}'/></w:numPr>"
            )
        )
    path = folder / "a.docx"
    document.save(str(path))
    return path


LEVEL = (
    '<w:lvl w:ilvl="{}"><w:start w:val="1"/><w:numFmt w:val="{}"/><w:lvlText w:val="{}"/></w:lvl>'
)


def test_restart_continuation_and_bullets(tmp_path: Path) -> None:
    numbering = (
        '<w:abstractNum w:abstractNumId="0">'
        + LEVEL.format(0, "decimal", "%1.")
        + LEVEL.format(1, "decimal", "%1.%2.")
        + "</w:abstractNum>"
        + '<w:abstractNum w:abstractNumId="1">'
        + LEVEL.format(0, "bullet", "\uf0b7")
        + "</w:abstractNum>"
        + '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>'
        + '<w:num w:numId="2"><w:abstractNumId w:val="0"/></w:num>'
        + '<w:num w:numId="3"><w:abstractNumId w:val="0"/>'
        + '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="5"/></w:lvlOverride></w:num>'
        + '<w:num w:numId="4"><w:abstractNumId w:val="1"/></w:num>'
    )
    # 1 и 2 считают вместе, 3 начинает с пяти, 0 и 9 означают «без номера»
    order = [("1", 1), ("2", 1), ("4", 0), ("2", 0), ("3", 0), ("3", 0), ("0", 0), ("9", 0)]
    lines = read_docx(save_list(tmp_path, numbering, order)).splitlines()

    assert lines == ["1.1. t0", "1.2. t1", "— t2", "2. t3", "5. t4", "6. t5", "t6", "t7"]


@pytest.mark.parametrize(
    ("number", "kind", "expected"),
    [
        (1, "russianLower", "а"),
        (8, "russianLower", "з"),
        (10, "russianUpper", "К"),
        (26, "russianLower", "ы"),
        (30, "russianLower", "аа"),
        (27, "lowerLetter", "aa"),
        (14, "upperRoman", "XIV"),
        (3, "decimalZero", "03"),
        (7, "chicago", "7"),
    ],
)
def test_number_formats(number: int, kind: str, expected: str) -> None:
    assert _format(number, kind) == expected
