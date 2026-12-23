import re

SECTION = re.compile(r"^(?P<number>\d+)\.?\s+\S.{0,150}(?<![.;:,])$")


def mark_sections(lines: list[str]) -> list[str]:
    """Находит названия разделов, которые набраны обычным текстом.

    «2. Сроки» считается разделом, только если следом идёт пункт 2.1. Иначе это может
    быть элемент списка.
    """
    marked = []
    for line, following in zip(lines, [*lines, ""][1:], strict=True):
        match = SECTION.match(line)
        first_clause = match and re.match(rf"{match['number']}\.1[.\s]", following)
        marked.append(f"## {line}" if first_clause else line)
    return marked
