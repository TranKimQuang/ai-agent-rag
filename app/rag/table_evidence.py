"""Experimental extraction of text-layer PDF table cells with exact source locators."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pymupdf

from app.models import Chunk


@dataclass(frozen=True)
class TableCellEvidence:
    chunk: Chunk
    table_index: int
    row_index: int
    column_index: int
    table_bbox: tuple[float, float, float, float]
    cell_bbox: tuple[float, float, float, float]
    row_label: str
    column_label: str
    raw_value: str


_NUMERIC_CELL = re.compile(r"^[<>≤≥~]?\s*[+-]?(?:\d+(?:[.,]\d+)?|\.\d+)(?:[eE][+-]?\d+)?\s*%?(?:\s*[±]\s*\d+(?:[.,]\d+)?\s*%?)?$")


def extract_table_cells(
    content: bytes, *, document_id: str, filename: str
) -> list[TableCellEvidence]:
    """Return readable, labeled numeric cells. No OCR or inference of missing values."""
    cells: list[TableCellEvidence] = []
    with pymupdf.open(stream=content, filetype="pdf") as pdf:
        for page_index, page in enumerate(pdf, 1):
            for table_index, table in enumerate(page.find_tables().tables, 1):
                headers = [str(name or "").strip() for name in table.header.names]
                rows = table.extract()
                first_data_row = 0 if table.header.external else 1
                if len(headers) != table.col_count or not any(headers[1:]):
                    continue
                for row_index, row in enumerate(rows[first_data_row:], first_data_row):
                    if len(row) != len(headers) or not row[0] or not str(row[0]).strip():
                        continue
                    row_label = " ".join(str(row[0]).split())
                    for column_index, value in enumerate(row[1:], 1):
                        box = table.rows[row_index].cells[column_index]
                        column_label = " ".join(headers[column_index].split())
                        raw = " ".join(str(value or "").split())
                        if not box or not column_label or _NUMERIC_CELL.fullmatch(raw) is None:
                            continue
                        chunk = Chunk(
                            id=f"{document_id}:p{page_index}:t{table_index}:r{row_index+1}:c{column_index+1}",
                            document_id=document_id, filename=filename, page=page_index,
                            text=f"Table {table_index} on page {page_index}; row: {row_label}; "
                                 f"column: {column_label}; cell: {raw}",
                        )
                        cells.append(TableCellEvidence(
                            chunk, table_index, row_index + 1, column_index + 1,
                            tuple(table.bbox), tuple(box), row_label, column_label, raw,
                        ))
    return cells
