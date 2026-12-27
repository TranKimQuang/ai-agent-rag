from __future__ import annotations

import copy
import shutil
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output" / "BaoCaoDoAn_AI_Agent_RAG_Ontology_TranKimQuang_Updated_FinalResults.docx"
BACKUP = ROOT / "output" / "backup_before_submission_polish.docx"
OUTPUT = ROOT / "output" / "BaoCaoDoAn_AI_Agent_RAG_Ontology_TranKimQuang_SubmissionReady.docx"


def replace_paragraph(paragraph: Paragraph, text: str) -> None:
    if paragraph.runs:
        paragraph.runs[0].text = text
        for run in paragraph.runs[1:]:
            run.text = ""
    else:
        paragraph.add_run(text)


def find_one(document: Document, text: str) -> Paragraph:
    matches = [p for p in document.paragraphs if p.text == text]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph {text!r}, found {len(matches)}")
    return matches[0]


def insert_paragraph_after(paragraph: Paragraph, text: str = "", style: str | None = None) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new = Paragraph(new_p, paragraph._parent)
    if style:
        new.style = style
    if text:
        new.add_run(text)
    return new


def insert_paragraph_before(paragraph: Paragraph, text: str = "", style: str | None = None) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addprevious(new_p)
    new = Paragraph(new_p, paragraph._parent)
    if style:
        new.style = style
    if text:
        new.add_run(text)
    return new


def insert_paragraph_after_element(document: Document, element, text: str = "", style: str | None = None) -> Paragraph:
    new_p = OxmlElement("w:p")
    element.addnext(new_p)
    new = Paragraph(new_p, document)
    if style:
        new.style = style
    if text:
        new.add_run(text)
    return new


def set_cell_text(cell, text: str) -> None:
    replace_paragraph(cell.paragraphs[0], text)
    for paragraph in cell.paragraphs[1:]:
        replace_paragraph(paragraph, "")


def set_table_rows(table: Table, rows: list[list[str]]) -> None:
    while len(table.rows) > len(rows):
        table._tbl.remove(table.rows[-1]._tr)
    while len(table.rows) < len(rows):
        table._tbl.append(copy.deepcopy(table.rows[-1]._tr))
    for row, values in zip(table.rows, rows, strict=True):
        if len(row.cells) != len(values):
            raise ValueError("Unexpected table column count")
        for cell, value in zip(row.cells, values, strict=True):
            set_cell_text(cell, value)


def clone_table_after(document: Document, reference: Table, anchor, rows: list[list[str]]) -> Table:
    cloned = copy.deepcopy(reference._tbl)
    anchor.addnext(cloned)
    table = Table(cloned, document)
    set_table_rows(table, rows)
    return table


def create_caption_after(document: Document, anchor, suffix: str, displayed_number: int) -> Paragraph:
    p = document.add_paragraph(style="Caption")
    p._p.getparent().remove(p._p)
    anchor.addnext(p._p)
    p.alignment = 1
    p.add_run("Bảng ")

    run = p.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    run._r.append(begin)

    run = p.add_run()
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " SEQ Bảng \\* ARABIC "
    run._r.append(instruction)

    run = p.add_run()
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    run._r.append(separate)

    p.add_run(str(displayed_number))

    run = p.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(end)
    p.add_run(suffix)
    return p


def set_seq_result(paragraph: Paragraph, number: int) -> None:
    separated = False
    for child in paragraph._p.iter():
        if child.tag == qn("w:fldChar"):
            field_type = child.get(qn("w:fldCharType"))
            if field_type == "separate":
                separated = True
            elif field_type == "end":
                separated = False
        elif separated and child.tag == qn("w:t"):
            child.text = str(number)
            return


def renumber_table_captions(document: Document) -> None:
    number = 0
    for node in document.element.body.iterchildren():
        if node.tag != qn("w:p"):
            continue
        paragraph = Paragraph(node, document)
        if paragraph.style.name == "Caption" and paragraph.text.startswith("Bảng "):
            number += 1
            set_seq_result(paragraph, number)


def enable_field_updates(document: Document) -> None:
    settings = document.settings.element
    update = settings.find(qn("w:updateFields"))
    if update is None:
        update = OxmlElement("w:updateFields")
        settings.append(update)
    # Fields are refreshed explicitly in Microsoft Word after this script runs.
    # Keep automatic update-on-open disabled so LibreOffice/Google Docs does not
    # recalculate (and occasionally blank) the Word-generated table of contents.
    update.set(qn("w:val"), "false")


def remove_element(element) -> None:
    parent = element.getparent()
    if parent is not None:
        parent.remove(element)


def remove_appendix_three(document: Document) -> None:
    heading = find_one(document, "PHỤ LỤC 3  TRẠNG THÁI HOÀN THIỆN VÀ VIỆC CÒN LẠI")
    node = heading._p
    while node is not None and node.tag != qn("w:sectPr"):
        next_node = node.getnext()
        remove_element(node)
        node = next_node

    # Remove a stale visible TOC entry if the field result is not refreshed yet.
    for p_node in list(document.element.xpath(".//w:p")):
        paragraph = Paragraph(p_node, document)
        if paragraph.text.startswith("PHỤ LỤC 3"):
            remove_element(p_node)


def replace_appendix_one(document: Document) -> None:
    heading = find_one(document, "PHỤ LỤC 1  CÂU HỎI NĂNG LỰC VÀ SPARQL")
    appendix_two = find_one(document, "PHỤ LỤC 2  ARTIFACT VÀ KHẢ NĂNG TÁI LẬP")

    node = heading._p.getnext()
    while node is not None and node is not appendix_two._p:
        next_node = node.getnext()
        remove_element(node)
        node = next_node

    queries = [
        (
            "CQ01. Bài báo nào sử dụng một dataset cụ thể?",
            "PREFIX qa: <https://example.org/document-qa#>  SELECT ?paper ?dataset WHERE { ?paper a qa:Paper ; qa:usesDataset ?dataset . }",
        ),
        (
            "CQ02. Phương pháp nào giải quyết một task cụ thể?",
            "PREFIX qa: <https://example.org/document-qa#>  SELECT ?method ?task WHERE { ?method a qa:Method ; qa:solvesTask ?task . }",
        ),
        (
            "CQ03. Chunk nào nhắc đến một concept cụ thể?",
            "PREFIX qa: <https://example.org/document-qa#>  SELECT ?chunk ?concept WHERE { ?chunk a qa:Chunk ; qa:mentionsConcept ?concept . }",
        ),
        (
            "CQ04. Những concept nào có quan hệ trực tiếp với một concept?",
            "PREFIX qa: <https://example.org/document-qa#>  PREFIX skos: <http://www.w3.org/2004/02/skos/core#>  SELECT ?concept ?related WHERE { VALUES ?relation { qa:relatedTo skos:broader skos:narrower } ?concept ?relation ?related . }",
        ),
        (
            "CQ05. Từ paper có thể truy vết đến chunk và concept bằng đường đi nào?",
            "PREFIX qa: <https://example.org/document-qa#>  SELECT ?paper ?section ?chunk ?concept WHERE { ?paper a qa:Paper ; qa:hasSection ?section . ?section qa:hasChunk ?chunk . ?chunk qa:mentionsConcept ?concept . }",
        ),
        (
            "CQ06. Bài báo được đánh giá bằng metric nào?",
            "PREFIX qa: <https://example.org/document-qa#>  SELECT ?paper ?metric WHERE { ?paper a qa:Paper ; qa:evaluatedBy ?metric . }",
        ),
        (
            "CQ07. Một paper chứa những section và chunk nào?",
            "PREFIX qa: <https://example.org/document-qa#>  SELECT ?paper ?section ?chunk WHERE { ?paper a qa:Paper ; qa:hasSection ?section . ?section qa:hasChunk ?chunk . }",
        ),
        (
            "CQ08. Concept nào có concept rộng hơn trong phân cấp?",
            "PREFIX qa: <https://example.org/document-qa#>  PREFIX skos: <http://www.w3.org/2004/02/skos/core#>  SELECT ?concept ?broader WHERE { ?concept skos:broader ?broader . }",
        ),
        (
            "CQ09. Hybrid Search có liên quan đến những phương pháp retrieval nào?",
            "PREFIX qa: <https://example.org/document-qa#>  SELECT ?related WHERE { qa:HybridSearch qa:relatedTo ?related . }",
        ),
        (
            "CQ10. Chunk nào là evidence cho một kết quả?",
            "PREFIX qa: <https://example.org/document-qa#>  SELECT ?paper ?result ?chunk WHERE { ?paper a qa:Paper ; qa:hasResult ?result . ?result qa:hasEvidence ?chunk . }",
        ),
    ]

    anchor = heading
    for title, query in queries:
        title_p = insert_paragraph_after(anchor, title, "Normal")
        title_p.runs[0].bold = True
        title_p.paragraph_format.keep_with_next = True
        query_p = insert_paragraph_after(title_p, query, "Normal")
        for run in query_p.runs:
            run.font.name = "Courier New"
            run.font.size = Pt(9)
        query_p.paragraph_format.left_indent = Pt(18)
        query_p.paragraph_format.space_after = Pt(6)
        anchor = query_p


def add_class_row(document: Document) -> None:
    table = document.tables[0]
    if any("64CNTT_CLC" in cell.text for row in table.rows for cell in row.cells):
        return
    table._tbl.append(copy.deepcopy(table.rows[-1]._tr))
    set_cell_text(table.rows[-1].cells[0], "Lớp:")
    set_cell_text(table.rows[-1].cells[1], "64CNTT_CLC")


def update_environment_table(document: Document) -> None:
    table = document.tables[7]
    rows = [
        ["Thành phần", "Công nghệ / cấu hình"],
        ["Backend", "Python, FastAPI, Pydantic"],
        ["PDF", "PyMuPDF"],
        ["Chunking", "180 từ/chunk, chồng lấn 40 từ"],
        ["Sparse retrieval", "rank-bm25"],
        ["Embedding", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"],
        ["Ontology", "RDFLib, OWL/RDF/XML, SKOS, SPARQL"],
        ["LLM local", "Qwen3:4b qua Ollama"],
        ["Reranker tùy chọn", "cross-encoder/ms-marco-MiniLM-L6-v2"],
        ["Evidence Gate", "Ontology ≥ 0,80; semantic ≥ 0,55 và overlap ≥ 2; BM25 + semantic ≥ 0,40 và overlap ≥ 3; cross-encoder ≥ 0,50 và overlap ≥ 3"],
        ["CPU / RAM", "AMD Ryzen 5 5500U; 16 GB RAM (15,3 GB khả dụng)"],
        ["GPU", "NVIDIA GeForce GTX 1650; 4 GB VRAM"],
        ["Lưu trữ hiện tại", "Bộ nhớ trong tiến trình; chưa chuyển PostgreSQL/pgvector"],
    ]
    set_table_rows(table, rows)


def move_independent_evaluation(document: Document) -> None:
    h_eval = find_one(document, "5.10 Đánh giá độc lập Answer Agent và claim-level verifier")
    eval_body = h_eval._p.getnext()
    h_rq = find_one(document, "5.8 Kết luận theo câu hỏi nghiên cứu")
    h_limit = find_one(document, "5.9 Hạn chế")

    h_rq._p.addprevious(h_eval._p)
    h_eval._p.addnext(eval_body)

    replace_paragraph(h_eval, "5.8 Đánh giá độc lập Answer Agent và claim-level verifier")
    replace_paragraph(h_rq, "5.9 Kết luận theo câu hỏi nghiên cứu")
    replace_paragraph(h_limit, "5.10 Hạn chế")


def add_final_test_results(document: Document) -> None:
    anchor = find_one(
        document,
        "Kết quả này trả lời RQ3 theo hướng tiêu cực: vocabulary được phát triển trên development chưa khái quát tốt sang paper mới. Nguyên nhân có thể gồm domain shift giữa các paper, alias chưa bao phủ cách diễn đạt mới, semantic threshold không phù hợp cho chủ đề chưa gặp và số quan hệ giữa concept còn hạn chế. Hệ thống không tuning lại trên held-out sau khi phát hiện vấn đề.",
    )
    reference = document.tables[14]

    caption = create_caption_after(
        document,
        anchor._p,
        ". Kết quả Selective Ontology trên final unseen test",
        14,
    )
    table = clone_table_after(
        document,
        reference,
        caption._p,
        [
            ["Cấu hình", "Recall@5", "MRR@5", "nDCG@5"],
            ["Hybrid", "0,4286", "0,3286", "0,3303"],
            ["Hybrid + Ontology cố định", "0,4286", "0,3315", "0,3318"],
            ["Selective Ontology (τ = 0,85)", "0,4286", "0,3315", "0,3318"],
        ],
    )
    summary = insert_paragraph_after_element(
        document,
        table._tbl,
        "Final test gồm 20 paper, 1.039 chunk và 28 câu có evidence. Selective Ontology giữ nguyên Recall@5, tăng nhẹ MRR@5 và nDCG@5; gate can thiệp 2/28 câu, cải thiện một gold rank trong Top-5, không làm xấu và không làm mất câu nào khỏi Top-5. Ontology cố định và Selective Ontology hòa nhau trên tập này; lợi ích của gate chọn lọc là kiểm soát rõ khi nào Ontology được phép tác động.",
        "Normal",
    )
    label = insert_paragraph_after(summary, "Chi tiết hai trường hợp gate can thiệp", "Normal")
    label.runs[0].bold = True
    label.paragraph_format.keep_with_next = True
    clone_table_after(
        document,
        reference,
        label._p,
        [
            ["Câu hỏi", "Concept", "Gold rank", "Kết quả"],
            ["How does the word segmentation method work?", "WordSegmentation", "4 → 3", "Cải thiện một bậc"],
            ["What are the differences with previous applications of neural networks for this task?", "NeuralNetwork", "Ngoài Top-5 → ngoài Top-5", "Không đổi"],
        ],
    )


def main() -> None:
    if not BACKUP.exists():
        shutil.copy2(SOURCE, BACKUP)
    document = Document(SOURCE)

    # Cover text: use real spaces rather than relying on line breaks between words.
    cover_old = "XÂY DỰNG HỆ THỐNG AI AGENT HỖ TRỢ HỎI ĐÁP\nTÀI LIỆU KHOA HỌC DỰA TRÊN RAG\nTĂNG CƯỜNG ONTOLOGY"
    cover_new = "XÂY DỰNG HỆ THỐNG AI AGENT HỖ TRỢ HỎI ĐÁP TÀI LIỆU KHOA HỌC DỰA TRÊN RAG TĂNG CƯỜNG ONTOLOGY"
    covers = [p for p in document.paragraphs if p.text == cover_old]
    if len(covers) != 2:
        raise ValueError(f"Expected two cover titles, found {len(covers)}")
    for paragraph in covers:
        replace_paragraph(paragraph, cover_new)

    add_class_row(document)

    replace_paragraph(
        find_one(
            document,
            "Chương 1 trình bày cơ sở lý thuyết và nghiên cứu liên quan. Chương 2 phân tích yêu cầu và thiết kế hệ thống. Chương 3 mô tả phương pháp đề xuất, Ontology và cơ chế điều phối Agent. Chương 4 trình bày cài đặt và thiết kế thực nghiệm. Chương 5 báo cáo kết quả, phân tích lỗi, giới hạn và kế hoạch thực nghiệm cuối cùng. Phần kết luận tổng hợp đóng góp và hướng phát triển.",
        ),
        "Chương 1 trình bày cơ sở lý thuyết và nghiên cứu liên quan. Chương 2 phân tích yêu cầu và thiết kế hệ thống. Chương 3 mô tả phương pháp đề xuất, Ontology và cơ chế điều phối Agent. Chương 4 trình bày cài đặt và thiết kế thực nghiệm. Chương 5 báo cáo kết quả retrieval, Answer Agent, đánh giá độc lập, kết luận theo câu hỏi nghiên cứu và các giới hạn. Phần kết luận tổng hợp đóng góp và hướng phát triển.",
    )

    replace_paragraph(
        find_one(
            document,
            "PDF được đọc theo trang bằng PyMuPDF. Văn bản được làm sạch khoảng trắng và chia thành chunk có phần chồng lấn để giảm nguy cơ cắt mất ngữ cảnh tại biên. Mỗi chunk lưu document_id, filename, page và chunk_id. Cách lưu này cho phép truy hồi và citation sử dụng cùng một đơn vị nguồn.",
        ),
        "PDF được đọc theo trang bằng PyMuPDF. Văn bản được làm sạch khoảng trắng và chia theo cửa sổ 180 từ, chồng lấn 40 từ; bước dịch cửa sổ là 140 từ. Thiết lập này giảm nguy cơ cắt mất ngữ cảnh tại biên. Mỗi chunk lưu document_id, filename, page và chunk_id để truy hồi và citation sử dụng cùng một đơn vị nguồn.",
    )
    replace_paragraph(
        find_one(
            document,
            "Evidence gate dùng điểm retrieval, semantic signal, lexical overlap và Ontology signal để quyết định có gọi LLM. Khi được chấp nhận, Agent gửi các chunk đã đánh số câu cho Qwen3:4b. Model tạo claim và chọn sentence ID; server kiểm tra ID, lấy quote và gắn filename, page, chunk ID từ dữ liệu thật.",
        ),
        "Evidence Gate dùng bốn nhánh điều kiện đã khóa trên development: Ontology score ≥ 0,80; semantic score ≥ 0,55 với lexical overlap ≥ 2; kết hợp BM25 và semantic score ≥ 0,40 với overlap ≥ 3; hoặc cross-encoder score ≥ 0,50 với overlap ≥ 3. Nếu không nhánh nào đạt, hệ thống từ chối trước khi gọi LLM. Khi được chấp nhận, Agent gửi các chunk đã đánh số câu cho Qwen3:4b; server xác minh sentence ID, lấy quote và gắn filename, page, chunk ID từ dữ liệu thật.",
    )
    update_environment_table(document)

    rounding_anchor = find_one(
        document,
        "Ontology re-ranking tăng Recall@5 khoảng 0,0128, MRR@5 khoảng 0,0053 và nDCG@5 khoảng 0,0066. Tuy nhiên, paired bootstrap 10.000 mẫu cho thấy khoảng tin cậy 95% của cả ba chênh lệch đều chứa 0; p hai phía tương ứng là 0,7725, 0,3350 và 0,4348. Vì vậy, development chỉ cung cấp tín hiệu Ontology có thể ảnh hưởng đến thứ hạng khi coverage tăng, chưa đủ để kết luận cải thiện ổn định ở mức ý nghĩa 0,05.",
    )
    note = insert_paragraph_before(
        rounding_anchor,
        "Ghi chú: Các chênh lệch được tính từ giá trị gốc trước khi làm tròn bốn chữ số thập phân.",
        "Normal",
    )
    note.runs[0].italic = True
    note.runs[0].font.size = Pt(11)

    figure_caption = find_one(document, "Hình 4. Ví dụ so sánh Hybrid và Hybrid có Ontology re-ranking")
    scale_note = insert_paragraph_after(
        figure_caption,
        "Lưu ý: điểm Hybrid trong JSON là S_RRF thô; nhánh Ontology chuẩn hóa S_RRF theo max(S_RRF) rồi mới áp dụng bonus Ontology. Hai giá trị score vì vậy không nằm trên cùng thang tuyệt đối và không được dùng để suy ra mức cải thiện 30 lần.",
        "Normal",
    )
    scale_note.runs[0].italic = True
    scale_note.runs[0].font.size = Pt(11)

    add_final_test_results(document)
    move_independent_evaluation(document)
    replace_appendix_one(document)
    remove_appendix_three(document)

    renumber_table_captions(document)
    enable_field_updates(document)
    document.save(OUTPUT)
    print(f"Backup: {BACKUP}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
