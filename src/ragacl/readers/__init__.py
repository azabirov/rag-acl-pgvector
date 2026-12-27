"""Чтение файлов Word и PDF.

Каждый файл превращается в тот же текст, что и .md: разделы начинаются с «## »,
пункты — с номера. Дальше все документы обрабатываются одинаково.

Если часть текста прочитать нельзя, файл не загружается, а ошибка попадает в отчёт: молча
потерянный пункт хуже, чем незагруженный документ.
"""

from collections.abc import Callable
from pathlib import Path

from ragacl.readers.docx import read_docx
from ragacl.readers.errors import DocumentError
from ragacl.readers.pdf import read_pdf

READERS: dict[str, Callable[[Path], str]] = {".docx": read_docx, ".pdf": read_pdf}

__all__ = ["READERS", "DocumentError"]
