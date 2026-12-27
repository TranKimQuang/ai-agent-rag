from __future__ import annotations

import copy
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output" / "BaoCaoDoAn_AI_Agent_RAG_Ontology_TranKimQuang_Draft_20261003.docx"
OUTPUT = ROOT / "output" / "BaoCaoDoAn_AI_Agent_RAG_Ontology_TranKimQuang_Updated_FinalResults.docx"


def replace_paragraph(paragraph, text: str) -> None:
    """Replace visible text while retaining paragraph and first-run formatting."""
    if paragraph.runs:
        paragraph.runs[0].text = text
        for run in paragraph.runs[1:]:
            run.text = ""
    else:
        paragraph.add_run(text)


def find_paragraph(document: Document, exact_text: str):
    matches = [p for p in document.paragraphs if p.text == exact_text]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph {exact_text!r}, found {len(matches)}")
    return matches[0]


def replace_by_exact(document: Document, old: str, new: str) -> None:
    replace_paragraph(find_paragraph(document, old), new)


def replace_cell_text(cell, text: str) -> None:
    first = cell.paragraphs[0]
    replace_paragraph(first, text)
    for paragraph in cell.paragraphs[1:]:
        replace_paragraph(paragraph, "")


def set_table_rows(table, rows: list[list[str]]) -> None:
    if len(table.rows) != len(rows):
        raise ValueError(f"Table row mismatch: {len(table.rows)} != {len(rows)}")
    for row, values in zip(table.rows, rows):
        if len(row.cells) != len(values):
            raise ValueError(f"Table column mismatch: {len(row.cells)} != {len(values)}")
        for cell, value in zip(row.cells, values):
            replace_cell_text(cell, value)


def extend_table_to_rows(table, row_count: int) -> None:
    while len(table.rows) < row_count:
        table._tbl.append(copy.deepcopy(table.rows[-1]._tr))


def replace_caption_suffix(document: Document, full_text: str, new_suffix: str) -> None:
    """Replace only the text after a SEQ field so automatic numbering survives."""
    paragraph = find_paragraph(document, full_text)
    if len(paragraph.runs) < 7 or "fldChar" not in [node.tag.split("}")[-1] for node in paragraph.runs[1]._r]:
        raise ValueError(f"Caption field structure not found: {full_text!r}")
    paragraph.runs[-1].text = new_suffix


def replace_first_text_node(document: Document, full_text: str, new_text: str) -> None:
    """Update TOC/list text while retaining hyperlinks, tabs and page-number fields."""
    paragraph = find_paragraph(document, full_text)
    text_nodes = list(paragraph._p.iter(qn("w:t")))
    if not text_nodes:
        raise ValueError(f"No text node found: {full_text!r}")
    text_nodes[0].text = new_text


def enable_field_updates(document: Document) -> None:
    settings = document.settings.element
    update = settings.find(qn("w:updateFields"))
    if update is None:
        update = OxmlElement("w:updateFields")
        settings.append(update)
    update.set(qn("w:val"), "true")


def copy_core_properties(source: Document, target: Document) -> None:
    target.core_properties.title = source.core_properties.title
    target.core_properties.subject = source.core_properties.subject
    target.core_properties.author = source.core_properties.author
    target.core_properties.keywords = source.core_properties.keywords
    target.core_properties.comments = source.core_properties.comments


def main() -> None:
    document = Document(SOURCE)

    replace_by_exact(
        document,
        "Báo cáo vẫn đang được hoàn thiện; tôi mong tiếp tục nhận được góp ý để cải thiện phương pháp, thực nghiệm và cách trình bày kết quả.",
        "Tôi trân trọng các góp ý đã giúp hoàn thiện phương pháp, khóa quy trình đánh giá và trình bày trung thực cả kết quả tích cực lẫn các giới hạn còn lại của hệ thống.",
    )

    replace_by_exact(
        document,
        "Ontology mô tả cấu trúc Paper–Section–Chunk, các concept nghiên cứu và cấu hình Result–Method–Model–Dataset–Metric–Value. Phiên bản hiện tại có 14 lớp, 25 object property, 9 datatype property và 73 cá thể; năm concept cốt lõi được ánh xạ thử nghiệm với Computer Science Ontology. Concept linking kết hợp alias và semantic similarity. Đánh giá development trên QASPER cho thấy sau khi mở rộng vocabulary, F1 concept linking tăng từ 0,270 lên 0,915 và Ontology re-ranking tăng Recall@5 của Hybrid từ 0,299 lên 0,312. Tuy nhiên, trên held-out 70 câu, Ontology chưa vượt Hybrid do độ phủ concept thấp. Kết quả âm này cho thấy giới hạn khái quát của vocabulary và là cơ sở cho phần phân tích lỗi.",
        "Ontology mô tả cấu trúc Paper–Section–Chunk, các concept nghiên cứu và cấu hình Result–Method–Model–Dataset–Metric–Value. Phiên bản cuối có 14 lớp, 25 object property, 10 datatype property và 76 cá thể; năm ánh xạ CSO ở mức exactMatch và ba ánh xạ ở mức closeMatch đã được rà soát. OWL-RL suy ra 1.095 triple mới, không phát hiện lỗi consistency và 10/10 competency question đạt yêu cầu. Trên development QASPER, Ontology re-ranking tăng Recall@5 từ 0,299 lên 0,312, nhưng paired bootstrap 10.000 mẫu chưa cho thấy khác biệt có ý nghĩa thống kê ở mức 0,05.",
    )
    replace_by_exact(
        document,
        "Prototype Answer Agent được đánh giá trên 50 câu answerable và hai câu strict unanswerable ở development. Với ba chunk, Answer-F1 đạt 0,314 và hệ thống từ chối đúng 2/2 câu unanswerable; với năm chunk, Answer-F1 tăng lên 0,366 nhưng chỉ từ chối đúng 1/2 câu. Kết quả hiện chưa thay thế human evaluation. Các bước tiếp theo gồm kiểm tra consistency bằng reasoner, đánh giá competency question bằng SPARQL, significance test, xây dựng test mới chưa xem và human evaluation có ít nhất hai người chấm trên một phần dữ liệu.",
        "Trên final test hoàn toàn chưa xem gồm 20 paper và 28 câu có evidence, Selective Ontology giữ nguyên Recall@5 ở mức 0,4286, đồng thời tăng MRR@5 từ 0,3286 lên 0,3315 và nDCG@5 từ 0,3303 lên 0,3318. Gate chỉ can thiệp 2/28 câu, cải thiện thứ hạng một câu và không làm xấu câu nào. Đánh giá thủ công độc lập trên 20 câu cho thấy 40% câu trả lời đúng, 65% citation hỗ trợ trực tiếp hoặc một phần và 75% quyết định trả lời hoặc từ chối là phù hợp. Vì vậy, đóng góp chính là cơ chế can thiệp Ontology có kiểm soát và quy trình đánh giá có thể tái lập; retrieval, lựa chọn evidence và trả lời đúng trọng tâm vẫn là các nút thắt.",
    )

    replace_by_exact(
        document,
        "On the QASPER development subset, vocabulary expansion improved concept-linking F1 from 0.270 to 0.915, while ontology reranking improved Hybrid Recall@5 from 0.299 to 0.312. The same gain did not generalize to the held-out subset, where limited ontology coverage resulted in a tie with the Hybrid baseline. The thesis therefore treats ontology generalization and evidence-supported answering as research questions rather than assuming that ontology enrichment always improves retrieval.",
        "On the QASPER development subset, ontology reranking improved Hybrid Recall@5 from 0.299 to 0.312, although a 10,000-sample paired bootstrap test found no statistically significant difference at the 0.05 level. On a sealed final test of 20 unseen papers and 28 evidence-labelled questions, Selective Ontology preserved Recall@5 at 0.4286 and produced small gains in MRR@5 and nDCG@5. The gate intervened in only 2 of 28 questions, improving one gold rank and harming none. A separate manual review of 20 locked questions measured 40% strict answer correctness, 65% direct-or-partial citation support, and 75% appropriate answer/refusal decisions. These results support a conservative claim: selective ontology intervention is controllable and safe in this experiment, but retrieval and evidence selection remain the main bottlenecks.",
    )

    set_table_rows(
        document.tables[8],
        [
            ["Tập", "Số paper", "Số câu hỏi", "Mục đích"],
            ["Development v3", "20", "78", "Phân tích lỗi, tăng vocabulary, chọn threshold và weight"],
            ["Held-out v3", "20", "70", "Đánh giá khái quát sau khi khóa cấu hình"],
            ["Answer development", "20", "50 answerable + 2 unanswerable", "Đánh giá prototype Answer Agent"],
            ["Final unseen test", "20", "28 câu có evidence", "Đánh giá một lần sau khi khóa cấu hình Selective Ontology"],
        ],
    )

    replace_by_exact(document, "4.7 Thực nghiệm còn phải hoàn thành", "4.7 Trạng thái các thực nghiệm bổ sung")
    replace_caption_suffix(
        document,
        "Bảng 9. Các thực nghiệm còn thiếu theo phản hồi của giảng viên",
        ". Kết quả hoàn thiện các thực nghiệm bổ sung",
    )
    set_table_rows(
        document.tables[10],
        [
            ["Hạng mục", "Kết quả", "Artifact đối chiếu"],
            ["Reasoner consistency", "PASS; 575 → 1.670 triple, 1.095 triple suy ra, 0 lỗi consistency", "ontology_quality_report.json"],
            ["Competency questions", "10/10 câu SPARQL đạt expected result", "ONTOLOGY_QUALITY_REPORT.md"],
            ["Significance", "Paired bootstrap 10.000 mẫu; các khoảng tin cậy chứa 0", "development_significance.json"],
            ["Natural unanswerable", "Đã mở rộng trong đánh giá 30 câu và tập khóa 20 câu", "human_evaluation_summary.json; human_review_final.json"],
            ["Human evaluation", "Hoàn thành đánh giá có hướng dẫn 30 câu và review độc lập 20 câu", "HUMAN_EVALUATION_REPORT.md; HUMAN_REVIEW_SUMMARY.md"],
            ["Final unseen test", "20 paper, 28 câu; chạy đúng một lần sau khi khóa cấu hình", "selective_ontology_final_once.json"],
        ],
    )

    replace_by_exact(
        document,
        "Ontology re-ranking tăng Recall@5 khoảng 0,0128, MRR@5 khoảng 0,0053 và nDCG@5 khoảng 0,0066. Chênh lệch nhỏ nên chưa thể kết luận cải thiện đáng tin cậy nếu chưa có confidence interval hoặc paired significance test. Kết quả chỉ cho thấy tín hiệu Ontology bắt đầu ảnh hưởng đến thứ hạng khi coverage được cải thiện.",
        "Ontology re-ranking tăng Recall@5 khoảng 0,0128, MRR@5 khoảng 0,0053 và nDCG@5 khoảng 0,0066. Tuy nhiên, paired bootstrap 10.000 mẫu cho thấy khoảng tin cậy 95% của cả ba chênh lệch đều chứa 0; p hai phía tương ứng là 0,7725, 0,3350 và 0,4348. Vì vậy, development chỉ cung cấp tín hiệu Ontology có thể ảnh hưởng đến thứ hạng khi coverage tăng, chưa đủ để kết luận cải thiện ổn định ở mức ý nghĩa 0,05.",
    )

    replace_by_exact(
        document,
        "Verifier đã chặn một số unsupported claim rõ ràng trong pilot, chẳng hạn citation chỉ mô tả Hybrid Search kết hợp BM25 và Semantic Search nhưng answer khẳng định Semantic Search trực tiếp sử dụng BM25. Thành phần này cần một tập supported/unsupported lớn hơn để đo precision, recall và false rejection trước khi bật mặc định.",
        "Trên 18 câu trả lời đã khóa trong thí nghiệm kiểm soát, whole-answer verifier chấp nhận 3 câu, trong khi claim-level runtime chấp nhận 11 câu nhờ 14 claim đi qua fast path khớp nguyên văn, một claim qua NLI và bảy claim qua LLM. Tuy nhiên, review thủ công độc lập trên 20 câu chỉ ghi nhận 40% câu trả lời đúng, 65% citation hỗ trợ trực tiếp hoặc một phần và 75% quyết định trả lời hoặc từ chối phù hợp. Do đó, verifier chấp nhận chỉ chứng minh citation hỗ trợ claim; nó không tự bảo đảm câu trả lời đúng trọng tâm, đầy đủ hoặc đúng cực tính.",
    )

    replace_by_exact(
        document,
        "5.8 Trả lời các câu hỏi nghiên cứu ở mốc hiện tại",
        "5.8 Kết luận theo câu hỏi nghiên cứu",
    )
    replace_caption_suffix(
        document,
        "Bảng 16. Kết luận tạm thời theo câu hỏi nghiên cứu",
        ". Kết luận cuối theo câu hỏi nghiên cứu",
    )

    set_table_rows(
        document.tables[17],
        [
            ["Câu hỏi", "Kết luận cuối", "Mức bằng chứng"],
            ["RQ1", "Selective Ontology giữ nguyên Recall@5 và tăng rất nhỏ MRR@5, nDCG@5 trên final test", "Final test khóa: 20 paper, 28 câu"],
            ["RQ2", "Gate chỉ can thiệp 2/28 câu, cải thiện một gold rank và không làm xấu câu nào", "Ablation Selective Ontology chạy một lần"],
            ["RQ3", "Vocabulary cố định chưa khái quát tốt; gate chọn lọc giới hạn tác hại nhưng coverage vẫn là điều kiện then chốt", "Development, held-out và final test"],
            ["RQ4", "Claim-level verifier giữ được nhiều claim có citation hơn, nhưng không bảo đảm nội dung đúng hoặc đầy đủ", "Review thủ công độc lập 20 câu"],
        ],
    )

    replacements = {
        "• Concept vocabulary chưa bao phủ đủ cách diễn đạt ở paper mới.": "• Final test còn nhỏ và gate chỉ can thiệp 2/28 câu; chưa đủ bằng chứng để khẳng định mức cải thiện lớn hoặc khái quát rộng.",
        "• Chưa có reasoner report và bảng kết quả SPARQL cho toàn bộ competency question.": "• Cải thiện retrieval trên development chưa có ý nghĩa thống kê ở mức 0,05.",
        "• Chưa có paired bootstrap hoặc confidence interval cho chênh lệch nhỏ trên development.": "• Đánh giá con người mới ở quy mô 30 câu có hướng dẫn và một review độc lập 20 câu; chưa phải nghiên cứu người dùng quy mô lớn.",
        "• Human evaluation chưa hoàn thành; các cột manual trong CSV hiện còn trống.": "• Một số nhãn QASPER unanswerable xung đột với evidence thực tế trong paper, nên không thể dùng nhãn này đơn lẻ để kết luận hallucination.",
        "• Tập unanswerable chỉ có hai câu và chưa đại diện cho câu hỏi tự nhiên.": "• Lỗi Answer Agent vẫn đến từ retrieval thiếu evidence, trích sai thực thể hoặc số lượng và câu trả lời quá chung.",
        "• LLM local có độ trễ khoảng 10–14 giây trong cấu hình thử nghiệm.": "• LLM cục bộ và các bước verifier làm tăng độ trễ; kết quả end-to-end trên tập độc lập trung bình 8,75 giây.",
        "• Dữ liệu vẫn lưu trong RAM và PDF scan chưa có OCR.": "• Dữ liệu vẫn lưu trong RAM và PDF scan chưa có OCR; đây là giới hạn triển khai, không phải đóng góp nghiên cứu cốt lõi.",
    }
    for old, new in replacements.items():
        replace_by_exact(document, old, new)

    replace_by_exact(
        document,
        "5.10 Kế hoạch thực nghiệm cuối",
        "5.10 Đánh giá độc lập Answer Agent và claim-level verifier",
    )
    replace_by_exact(
        document,
        "Giai đoạn tiếp theo sẽ xây dựng validation mới để cải thiện concept linking mà không sử dụng held-out cũ. Sau khi khóa vocabulary, threshold, Ontology weight và cấu hình Agent, hệ thống sẽ chạy trên một test set hoàn toàn chưa xem. Báo cáo cuối sẽ bổ sung confidence interval hoặc paired bootstrap, reasoner consistency, bảng competency question, natural unanswerable và human evaluation với ít nhất hai người chấm trên một phần dữ liệu.",
        "Tập đánh giá độc lập gồm 20 câu thuộc 20 paper, được khóa trước khi chạy mô hình và không dùng để điều chỉnh ngưỡng. Trong cấu hình end-to-end, chỉ 5/20 câu đi đến bước so sánh verifier, cho thấy retrieval và Evidence Gate vẫn là nút thắt trước bước xác minh claim. Khi dùng evidence chuẩn cho câu answerable và distractor cùng paper cho câu unanswerable, claim-level runtime chấp nhận 11/18 câu trả lời đã khóa, so với 3/18 của whole-answer verifier. Review thủ công tách riêng ba tiêu chí và ghi nhận 8/20 câu đúng, 13/20 citation hỗ trợ trực tiếp hoặc một phần và 15/20 quyết định trả lời hoặc từ chối phù hợp. Tập này được giữ nguyên như phép đánh giá độc lập và không tiếp tục dùng để tinh chỉnh hệ thống.",
    )

    replace_by_exact(
        document,
        "Đồ án đã xây dựng được prototype hỏi đáp tài liệu khoa học từ PDF đến câu trả lời có citation. Hệ thống tích hợp BM25, semantic retrieval, RRF, Ontology concept linking, re-ranking, evidence gate và Qwen3:4b local. Ontology đã tham gia trực tiếp vào retrieval và explanation thay vì chỉ tồn tại dưới dạng file mô tả.",
        "Đồ án đã xây dựng và đánh giá được hệ thống hỏi đáp tài liệu khoa học từ PDF đến câu trả lời có citation. Hệ thống tích hợp BM25, semantic retrieval, RRF, concept linking, Selective Ontology re-ranking, Evidence Gate, claim-level verifier và Qwen3:4b chạy cục bộ. Ontology không chỉ là file mô tả mà tham gia có điều kiện vào truy hồi, đồng thời cung cấp quan hệ và đường dẫn có thể kiểm tra.",
    )
    replace_by_exact(
        document,
        "Thực nghiệm cho thấy Ontology re-ranking cải thiện nhẹ trên development sau khi tăng coverage nhưng không generalize sang held-out. Kết quả này không bị che giấu hoặc tuning lại; nó chỉ ra rằng chất lượng concept linking và độ phủ vocabulary là điều kiện then chốt. Prototype Agent có thể trả citation và từ chối khi evidence yếu, nhưng đánh giá hallucination hiện chưa đủ lớn để đưa ra kết luận cuối cùng.",
        "Kết quả cuối cho thấy Selective Ontology là một mở rộng an toàn nhưng chỉ tạo cải thiện rất nhỏ: trên final test, Recall@5 không đổi, MRR@5 tăng khoảng 0,0030 và nDCG@5 tăng khoảng 0,0015; gate can thiệp 2/28 câu, cải thiện một câu và không làm xấu câu nào. Kết quả chấm thủ công cho thấy chất lượng phải được nhìn theo ba chiều riêng: độ đúng nội dung 40%, citation hỗ trợ trực tiếp hoặc một phần 65% và quyết định trả lời hoặc từ chối phù hợp 75%. Vì vậy, đóng góp có thể bảo vệ của đề tài là cơ chế can thiệp Ontology có kiểm soát, pipeline citation có thể truy vết và protocol đánh giá được khóa; không phải tuyên bố Ontology luôn cải thiện retrieval hoặc verifier đã giải quyết toàn bộ hallucination.",
    )

    future_replacements = {
        "• Xây dựng validation và test mới theo paper, bảo đảm test hoàn toàn chưa xem.": "• Mở rộng test paper-disjoint và human evaluation để tăng độ tin cậy của kết luận.",
        "• Mở rộng semantic concept linking và đo coverage theo nhóm chủ đề/câu hỏi.": "• Cải thiện retrieval, lựa chọn evidence và concept coverage chỉ trên development hoặc validation mới.",
        "• Rà soát CSO mapping, chạy reasoner consistency và kiểm thử competency question bằng SPARQL.": "• Bổ sung guard kiểm tra cực tính, đúng thực thể, số lượng và mức đầy đủ trước khi trả lời.",
        "• Bổ sung significance test cho retrieval và human evaluation cho answer/citation.": "• Tối ưu độ trễ claim-level verifier và tiếp tục tách fast path, NLI và LLM trong đánh giá.",
        "• Mở rộng natural unanswerable để đánh giá refusal và hallucination.": "• Cải thiện Result Graph như công cụ giải thích và phân tích lỗi trước khi cân nhắc dùng làm retriever.",
        "• Chuyển sang PostgreSQL/pgvector sau khi pipeline nghiên cứu ổn định.": "• Bổ sung OCR và PostgreSQL/pgvector ở giai đoạn triển khai, sau khi phương pháp nghiên cứu được khóa.",
    }
    for old, new in future_replacements.items():
        replace_by_exact(document, old, new)

    set_table_rows(
        document.tables[18],
        [
            ["Artifact", "Vai trò"],
            ["ontology/document_qa.owl", "Ontology RDF/XML"],
            ["evaluation/ontology_quality_report.json", "Reasoner, thống kê mô hình, competency question và CSO mapping"],
            ["evaluation/qasper_train_v3/development_significance.json", "Paired bootstrap 10.000 mẫu trên development"],
            ["evaluation/qasper_selective_protocol_v1/final_test/selective_ontology_final_once.json", "Kết quả Selective Ontology trên final test chạy một lần"],
            ["evaluation/qasper_human_evaluation_v1/human_evaluation_summary.json", "Human evaluation có hướng dẫn trên 30 câu"],
            ["evaluation/qasper_claim_verification_independent_v2/human_review_final.json", "Review thủ công độc lập trên 20 câu đã khóa"],
            ["evaluation/qasper_claim_verification_independent_v2/CLAIM_VERIFICATION_COMPARISON.md", "So sánh whole-answer và claim-level verifier"],
            ["Git commit e11124f7f1542916ff6092c7e62b830d812bf421", "Mốc thực thi final retrieval test"],
        ],
    )
    replace_by_exact(
        document,
        "Trước khi nộp bản cuối, cần cập nhật commit chính xác dùng cho từng bảng, model embedding và phiên bản, random seed nếu có, phiên bản Qwen/Ollama, driver GPU, thời gian chạy, cấu hình threshold và hash của dataset split. Các con số trong báo cáo phải được sinh hoặc kiểm tra lại từ artifact, không nhập thủ công mà không có nguồn.",
        "Các kết quả chính được lưu bằng JSON, CSV hoặc Markdown trong thư mục evaluation; final retrieval test ghi rõ commit thực thi, hash manifest và cấu hình đã khóa. Các số liệu trong chương kết quả được đối chiếu từ artifact tương ứng. Khi đóng gói bản nộp, cần giữ nguyên các file này cùng mã nguồn và checksum để bảo đảm khả năng tái lập.",
    )

    replace_by_exact(
        document,
        "PHỤ LỤC 3  CÁC MỤC CẦN HOÀN THIỆN TRƯỚC BẢN CUỐI",
        "PHỤ LỤC 3  TRẠNG THÁI HOÀN THIỆN VÀ VIỆC CÒN LẠI",
    )
    appendix_replacements = {
        "• Bổ sung MSSV, lớp và thông tin hành chính chính thức.": "• Còn phải bổ sung MSSV, lớp và thông tin hành chính chính thức trước khi nộp.",
        "• Cập nhật mục lục, danh mục bảng và danh mục hình trong Microsoft Word.": "• Còn phải cập nhật trường mục lục, danh mục bảng và danh mục hình trong Microsoft Word sau lần dàn trang cuối.",
        "• Rà soát toàn bộ Related Work và định dạng trích dẫn theo quy định của khoa.": "• Còn phải rà soát lần cuối định dạng trích dẫn và yêu cầu hành chính của khoa.",
        "• Chạy reasoner consistency và lưu log/artifact.": "• Đã hoàn thành reasoner consistency: PASS, 0 lỗi và lưu artifact.",
        "• Chạy 10 competency question, ghi expected result và actual result.": "• Đã hoàn thành 10/10 competency question với expected và actual result.",
        "• Thực hiện paired bootstrap hoặc confidence interval cho retrieval.": "• Đã hoàn thành paired bootstrap 10.000 mẫu và báo cáo confidence interval.",
        "• Mở rộng natural unanswerable và thực hiện human evaluation hai người chấm.": "• Đã hoàn thành human evaluation có hướng dẫn 30 câu và review độc lập 20 câu.",
        "• Khóa cấu hình và chạy test mới chưa xem đúng một lần.": "• Đã khóa cấu hình và chạy final unseen test đúng một lần trên 20 paper.",
        "• Thay các kết luận tạm thời bằng kết luận cuối dựa trên test mới.": "• Đã cập nhật kết luận cuối theo final test và kết quả chấm thủ công; không tuning lại trên các tập đã khóa.",
    }
    for old, new in appendix_replacements.items():
        replace_by_exact(document, old, new)

    replace_by_exact(
        document,
        "Bản OWL hiện có 14 lớp, 25 object property, 9 datatype property, 73 cá thể và 550 triple. Các kiểm thử cấu trúc RDF/XML và bản Turtle cho kết quả tương đương. Kiểm tra consistency bằng reasoner và báo cáo competency question sẽ được bổ sung trong vòng thực nghiệm tiếp theo.",
        "Bản OWL cuối có 14 lớp, 25 object property, 10 datatype property, 76 cá thể và 575 triple trước suy luận. OWL-RL mở rộng mô hình lên 1.670 triple, suy ra 1.095 triple mới và không phát hiện lỗi consistency. Cả 10 competency question đều đạt expected result; kết quả chi tiết được lưu trong ontology_quality_report.json.",
    )
    replace_by_exact(
        document,
        "Bảng trên phản ánh trạng thái cài đặt, không mặc định khẳng định cả năm ánh xạ đều đúng về mặt bản thể học. Trong lần hoàn thiện, từng cặp sẽ được đối chiếu với prefLabel, definition và phạm vi của CSO; ánh xạ không tương đương hoàn toàn sẽ chuyển sang closeMatch.",
        "Tám ánh xạ đã được đối chiếu thủ công với URI, prefLabel, definition và phạm vi của CSO 3.5. Năm cặp tương đương về phạm vi được giữ ở mức exactMatch; ba cặp chỉ gần nghĩa hoặc khác phạm vi được biểu diễn bằng closeMatch. Reasoner chỉ kiểm tra mô hình nội bộ và không tự chứng minh tương đương ngữ nghĩa với nguồn bên ngoài.",
    )
    extend_table_to_rows(document.tables[6], 9)
    set_table_rows(
        document.tables[6],
        [
            ["Concept nội bộ", "CSO topic", "Quan hệ hiện tại", "Trạng thái rà soát"],
            ["HumanEvaluation", "human_evaluation", "exactMatch", "Đã đối chiếu định nghĩa"],
            ["InformationRetrieval", "information_retrieval", "exactMatch", "Đã đối chiếu định nghĩa"],
            ["MachineTranslation", "machine_translations", "exactMatch", "Đã đối chiếu định nghĩa"],
            ["NaturalLanguageProcessing", "natural_language_processing", "exactMatch", "Đã đối chiếu định nghĩa"],
            ["TargetLanguage", "target_language", "exactMatch", "Đã đối chiếu định nghĩa"],
            ["QuestionAnswering", "question_answering", "closeMatch", "Khác phạm vi khái niệm"],
            ["RetrievalAugmentedGeneration", "retrieval-augmented_generation", "closeMatch", "Khác phạm vi khái niệm"],
            ["SemanticSearch", "semantic_search", "closeMatch", "Khác phạm vi khái niệm"],
        ],
    )

    toc_updates = {
        "4.7 Thực nghiệm còn phải hoàn thành\t27": "4.7 Trạng thái các thực nghiệm bổ sung",
        "5.8 Trả lời các câu hỏi nghiên cứu ở mốc hiện tại\t32": "5.8 Kết luận theo câu hỏi nghiên cứu",
        "5.10 Kế hoạch thực nghiệm cuối\t33": "5.10 Đánh giá độc lập Answer Agent và claim-level verifier",
        "PHỤ LỤC 3  CÁC MỤC CẦN HOÀN THIỆN TRƯỚC BẢN CUỐI\t38": "PHỤ LỤC 3  TRẠNG THÁI HOÀN THIỆN VÀ VIỆC CÒN LẠI",
        "Bảng 9. Các thực nghiệm còn thiếu theo phản hồi của giảng viên\t27": "Bảng 9. Kết quả hoàn thiện các thực nghiệm bổ sung",
        "Bảng 16. Kết luận tạm thời theo câu hỏi nghiên cứu\t32": "Bảng 16. Kết luận cuối theo câu hỏi nghiên cứu",
    }
    for old, new in toc_updates.items():
        replace_first_text_node(document, old, new)

    enable_field_updates(document)
    copy_core_properties(Document(SOURCE), document)
    document.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
