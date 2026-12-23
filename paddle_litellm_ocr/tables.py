"""Preserve HTML tables or convert them to GitHub-flavored Markdown."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Literal


@dataclass(frozen=True, slots=True)
class _Cell:
    text: str
    rowspan: int
    colspan: int


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[_Cell]] = []
        self._row: list[_Cell] | None = None
        self._cell_parts: list[str] | None = None
        self._rowspan = 1
        self._colspan = 1

    @staticmethod
    def _span(attributes: list[tuple[str, str | None]], name: str) -> int:
        raw_value = dict(attributes).get(name)
        try:
            value = int(raw_value) if raw_value is not None else 1
        except ValueError:
            return 1
        return max(1, value)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized = tag.lower()
        if normalized == "tr":
            self._row = []
        elif normalized in {"td", "th"} and self._row is not None:
            self._cell_parts = []
            self._rowspan = self._span(attrs, "rowspan")
            self._colspan = self._span(attrs, "colspan")
        elif normalized == "br" and self._cell_parts is not None:
            self._cell_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._cell_parts is not None:
            self._cell_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        normalized = tag.lower()
        if normalized in {"td", "th"} and self._cell_parts is not None:
            if self._row is not None:
                text = " ".join("".join(self._cell_parts).split())
                self._row.append(
                    _Cell(text, rowspan=self._rowspan, colspan=self._colspan)
                )
            self._cell_parts = None
        elif normalized == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", "<br>")


def _table_grid(rows: list[list[_Cell]]) -> list[list[str]]:
    occupied: dict[tuple[int, int], str] = {}
    max_column = 0
    for row_index, row in enumerate(rows):
        column = 0
        for cell in row:
            while (row_index, column) in occupied:
                column += 1
            for row_offset in range(cell.rowspan):
                for column_offset in range(cell.colspan):
                    position = (row_index + row_offset, column + column_offset)
                    occupied[position] = (
                        cell.text if position == (row_index, column) else ""
                    )
            column += cell.colspan
            max_column = max(max_column, column)

    if not occupied or max_column == 0:
        return []
    max_row = max(row for row, _column in occupied)
    return [
        [occupied.get((row, column), "") for column in range(max_column)]
        for row in range(max_row + 1)
    ]


def html_table_to_markdown(table_html: str) -> str:
    parser = _TableParser()
    parser.feed(table_html)
    grid = _table_grid(parser.rows)
    if not grid:
        return table_html

    def render_row(row: list[str]) -> str:
        return "| " + " | ".join(_escape_cell(value) for value in row) + " |"

    header = render_row(grid[0])
    separator = "| " + " | ".join("---" for _ in grid[0]) + " |"
    body = [render_row(row) for row in grid[1:]]
    return "\n".join([header, separator, *body])


_TABLE_PATTERN = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)


def normalize_tables(markdown: str, table_format: Literal["markdown", "html"]) -> str:
    if table_format == "html":
        return markdown
    return _TABLE_PATTERN.sub(
        lambda match: html_table_to_markdown(match.group(0)), markdown
    )
