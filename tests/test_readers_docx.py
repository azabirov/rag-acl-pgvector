from pathlib import Path

import docx
import pytest
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from ragacl.ingest import read_folder
from ragacl.readers import DocumentError
from ragacl.readers.docx import read_docx

CARD = "title: Командировки\naccess: [employees]\n"


def save(document: docx.document.Document, folder: Path) -> Path:
    path = folder / "a.docx"
    document.save(str(path))
    return path


def test_headings_clauses_and_tables(tmp_path: Path) -> None:
    document = docx.Document()
    document.add_paragraph("1. Общие положения", style="Heading 1")
    document.add_paragraph("1.1. Командировку согласует  руководитель.")
    document.add_paragraph("1.2. Суточные указаны в таблице.", style="Heading 2")
    table = document.add_table(rows=2, cols=2)
    for cell, value in zip(
        [c for row in table.rows for c in row.cells],
        ["Дней", "Сумма", "10.5", "700 рублей"],
        strict=True,
    ):
        cell.text = value
    document.add_paragraph("2. Сроки")
    document.add_paragraph("2.1. Отчёт сдают за 3 дня.")

    assert read_docx(save(document, tmp_path)).splitlines() == [
        "## 1. Общие положения",
        "1.1. Командировку согласует руководитель.",
        "1.2. Суточные указаны в таблице.",
        "| Дней | Сумма",
        "| 10.5 | 700 рублей",
        "## 2. Сроки",
        "2.1. Отчёт сдают за 3 дня.",
    ]


def test_nested_table_is_read_once(tmp_path: Path) -> None:
    document = docx.Document()
    cell = document.add_table(rows=1, cols=1).cell(0, 0)
    cell.text = "Лимиты"
    cell.add_table(rows=1, cols=1).cell(0, 0).text = "500 рублей"

    assert read_docx(save(document, tmp_path)) == "| Лимиты | 500 рублей"


def test_text_inside_content_control_is_kept_and_hidden_text_is_not(tmp_path: Path) -> None:
    document = docx.Document()
    paragraph = document.add_paragraph("Срок: ")
    control, content = OxmlElement("w:sdt"), OxmlElement("w:sdtContent")
    content.append(paragraph.add_run("5 дней")._r)
    control.append(content)
    paragraph._p.append(control)
    paragraph.add_run(" (черновик юриста)").font.hidden = True

    assert read_docx(save(document, tmp_path)) == "Срок: 5 дней"


def test_contents_do_not_become_clauses(tmp_path: Path) -> None:
    document = docx.Document()
    document.styles.add_style("toc 1", docx.enum.style.WD_STYLE_TYPE.PARAGRAPH)
    document.add_paragraph("1.1. Командировки ... 3", style="toc 1")
    document.add_paragraph("1.1. Командировки согласует руководитель.")

    assert read_docx(save(document, tmp_path)) == "1.1. Командировки согласует руководитель."


@pytest.mark.parametrize("tag", ["w:ins", "w:del"])
def test_pending_corrections_stop_the_import(tag: str, tmp_path: Path) -> None:
    document = docx.Document()
    paragraph = document.add_paragraph("Срок 5 дней.")
    change = OxmlElement(tag)
    change.set(qn("w:id"), "1")
    change.append(paragraph.runs[0]._r)
    paragraph._p.append(change)

    with pytest.raises(DocumentError, match="есть исправления"):
        read_docx(save(document, tmp_path))


def test_folder_reads_word_with_its_card(tmp_path: Path) -> None:
    document = docx.Document()
    document.add_paragraph("1.1. Командировку согласует руководитель.")
    path = save(document, tmp_path)
    (tmp_path / "~$a.docx").write_bytes(b"lock")
    with pytest.raises(DocumentError, match=r"a\.docx: рядом нужен файл a\.docx\.yaml"):
        read_folder(tmp_path)

    card = path.with_name("a.docx.yaml")
    card.write_text(CARD, encoding="utf-8")
    [source] = read_folder(tmp_path)
    assert (source.source_key, source.title) == ("a.docx", "Командировки")
    assert source.access == {"employees"}

    card.write_text("title: Командировки\n", encoding="utf-8")
    with pytest.raises(DocumentError, match="access"):
        read_folder(tmp_path)


@pytest.mark.parametrize("content", [b"", b"not a zip", b"PK\x03\x04 broken"])
def test_broken_file_is_reported_by_name(content: bytes, tmp_path: Path) -> None:
    (tmp_path / "b.docx").write_bytes(content)
    (tmp_path / "b.docx.yaml").write_text(CARD, encoding="utf-8")
    with pytest.raises(DocumentError, match=r"^b\.docx: файл повреждён"):
        read_folder(tmp_path)


def test_empty_document_is_rejected(tmp_path: Path) -> None:
    save(docx.Document(), tmp_path).with_name("a.docx.yaml").write_text(CARD, encoding="utf-8")
    with pytest.raises(DocumentError, match="нет текста"):
        read_folder(tmp_path)
