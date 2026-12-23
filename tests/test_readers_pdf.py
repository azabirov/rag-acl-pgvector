from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from ragacl.chunking import split_document
from ragacl.ingest import read_folder
from ragacl.readers import DocumentError
from ragacl.readers.pdf import _join, _without_running_titles, read_pdf

FILES = Path(__file__).parent / "files"
CARD = "title: Отпуск\naccess: [employees]\n"


def test_word_export_matches_original_clauses() -> None:
    """Регламент из corpus, сохранённый в Word крупным шрифтом, с колонтитулами."""
    path = FILES / "running-titles.pdf"
    assert len(PdfReader(path).pages) > 1
    [original] = [
        d
        for d in read_folder(FILES.parents[1] / "corpus" / "common")
        if d.source_key == "vacation.md"
    ]

    title, _, body = read_pdf(path).partition("\n")
    assert title == original.title
    assert split_document(title, body) == split_document(original.title, original.body)


@pytest.mark.parametrize(
    ("lines", "blocks"),
    [
        # ссылка на пункт в начале строки
        (
            ["1.1. Срок указан в пункте", "1.2 положения."],
            ["1.1. Срок указан в пункте 1.2 положения."],
        ),
        # дробное число в начале строки
        (["1.1. Ставка составляет", "1.5 процента."], ["1.1. Ставка составляет 1.5 процента."]),
        (["1.1. Ставка:", "1.5 процента."], ["1.1. Ставка: 1.5 процента."]),
        # в конце пункта забыли точку
        (["1.1. Первый", "1.2. Второй"], ["1.1. Первый", "1.2. Второй"]),
        # пункт 1.2 удалён, нумерация с пропуском
        (["1.1. Первый.", "1.3. Третий."], ["1.1. Первый.", "1.3. Третий."]),
        (
            ["1.1. Нужны:", "а) паспорт;", "б) заявление."],
            ["1.1. Нужны:", "а) паспорт;", "б) заявление."],
        ),
        # тире: середина предложения и список
        (["1.1. Свыше 5 дней", "— директор."], ["1.1. Свыше 5 дней — директор."]),
        (
            ["1.1. Нужны:", "— паспорт;", "— заявление."],
            ["1.1. Нужны:", "— паспорт;", "— заявление."],
        ),
        # дефис: часть слова, перенос, мягкий перенос
        (["Пишет офис-", "менеджер."], ["Пишет офис-менеджер."]),
        (
            ["Оформить коман-", "дировку. Командировку согласуют."],
            ["Оформить командировку. Командировку согласуют."],
        ),
        (["коман\u00ad", "дировка"], ["командировка"]),
    ],
)
def test_lines_become_paragraphs(lines: list[str], blocks: list[str]) -> None:
    assert _join(lines) == blocks


def test_only_repeated_edges_are_removed() -> None:
    pages = [
        ["ООО «Пример»", f"1.{n}. Пункт номер {'абв'[n]}.", "Важно.", "Важно.", f"{n} из 3"]
        for n in range(3)
    ]
    assert _without_running_titles(pages) == [
        [f"1.{n}. Пункт номер {'абв'[n]}.", "Важно."] for n in range(3)
    ]


def save(writer: PdfWriter, folder: Path) -> None:
    writer.write(folder / "a.pdf")
    (folder / "a.pdf.yaml").write_text(CARD, encoding="utf-8")


def test_scanned_page_is_reported(tmp_path: Path) -> None:
    writer = PdfWriter(clone_from=FILES / "running-titles.pdf")
    page = writer.add_blank_page(200, 200)
    image = DecodedStreamObject()
    image.set_data(b"\x00")
    image.update(
        {
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(1),
            NameObject("/Height"): NumberObject(1),
            NameObject("/ColorSpace"): NameObject("/DeviceGray"),
            NameObject("/BitsPerComponent"): NumberObject(8),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/XObject"): DictionaryObject({NameObject("/Im0"): image})}
    )
    save(writer, tmp_path)
    with pytest.raises(DocumentError, match=r"a\.pdf: страница \d — картинка без текста"):
        read_folder(tmp_path)


def test_unreadable_files_are_reported(tmp_path: Path) -> None:
    writer = PdfWriter(clone_from=FILES / "running-titles.pdf")
    writer.encrypt("secret", algorithm="RC4-128")
    save(writer, tmp_path)
    with pytest.raises(DocumentError, match="файл защищён"):
        read_folder(tmp_path)

    blank = PdfWriter()
    blank.add_blank_page(200, 200)
    save(blank, tmp_path)
    with pytest.raises(DocumentError, match="нет текста"):
        read_folder(tmp_path)

    for content in (b"", b"not a pdf", b"%PDF-1.7 broken"):
        (tmp_path / "a.pdf").write_bytes(content)
        with pytest.raises(DocumentError, match=r"a\.pdf: файл повреждён"):
            read_folder(tmp_path)
