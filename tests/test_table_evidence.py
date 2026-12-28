import pymupdf

from app.rag.table_evidence import extract_table_cells


def test_table_cell_preserves_row_column_value_and_source_bbox():
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=300)
        for x in (40, 160, 280):
            page.draw_line(pymupdf.Point(x, 60), pymupdf.Point(x, 150))
        for y in (60, 90, 120, 150):
            page.draw_line(pymupdf.Point(40, y), pymupdf.Point(280, y))
        for row, values in enumerate([("Model", "F1"), ("Model A", "91.2"), ("Baseline", "88.5")]):
            for col, value in enumerate(values):
                page.insert_text((48 + col * 120, 78 + row * 30), value)
        data = pdf.tobytes()
    cells = extract_table_cells(data, document_id="test", filename="table.pdf")
    assert len(cells) == 2
    assert [(cell.row_label, cell.column_label, cell.raw_value) for cell in cells] == [
        ("Model A", "F1", "91.2"), ("Baseline", "F1", "88.5"),
    ]
    assert cells[0].chunk.page == 1
    assert cells[0].cell_bbox[0] == 160
