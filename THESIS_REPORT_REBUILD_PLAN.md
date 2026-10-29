# KẾ HOẠCH CHUYỂN BÁO CÁO TIẾN ĐỘ THÀNH BÁO CÁO ĐỒ ÁN

Ngày khóa phạm vi: 20/10/2026

## 1. Quyết định phạm vi

Pipeline cốt lõi đã đủ để dùng làm hệ thống thử nghiệm của đồ án: xử lý PDF, BM25,
Semantic Search, Hybrid/RRF, concept linking, Ontology re-ranking, evidence gate,
Qwen3:4b local, citation validation và answer-support verifier. Không ưu tiên thêm
giao diện, PostgreSQL, pgvector, OCR hoặc framework Agent mới trước khi hoàn thành
báo cáo và đánh giá cuối.

Các việc còn lại tập trung vào phương pháp khoa học, đánh giá và trình bày; không
được mô tả là phát triển thêm pipeline cốt lõi.

## 2. Cấu trúc báo cáo đồ án mới

### Phần đầu

- Trang bìa và trang phụ bìa theo mẫu của khoa.
- Lời cam đoan, lời cảm ơn nếu mẫu yêu cầu.
- Tóm tắt tiếng Việt và Abstract tiếng Anh.
- Mục lục, danh mục hình, danh mục bảng và danh mục từ viết tắt.

### Chương 1. Giới thiệu

1. Bối cảnh và lý do chọn đề tài.
2. Vấn đề nghiên cứu.
3. Mục tiêu tổng quát và mục tiêu cụ thể.
4. Bốn câu hỏi nghiên cứu.
5. Phạm vi và giới hạn.
6. Đóng góp của đồ án.
7. Cấu trúc báo cáo.

### Chương 2. Cơ sở lý thuyết và nghiên cứu liên quan

1. Information Retrieval, BM25 và dense retrieval.
2. Sentence-BERT, cosine similarity và semantic search.
3. Hybrid retrieval và Reciprocal Rank Fusion.
4. Retrieval-Augmented Generation.
5. Ontology, Knowledge Graph, SKOS và Computer Science Ontology.
6. Ontology/KG-enhanced RAG.
7. Evidence grounding, citation verification và hallucination.
8. QASPER và các thước đo đánh giá.
9. Khoảng trống nghiên cứu mà đồ án giải quyết.

### Chương 3. Phân tích và thiết kế hệ thống

1. Yêu cầu chức năng và phi chức năng.
2. Kiến trúc tổng thể.
3. Luồng ingest PDF.
4. Luồng truy hồi và ontology-aware re-ranking.
5. Luồng AI Agent, evidence gate và citation validation.
6. Mô hình dữ liệu và các thành phần phần mềm.

### Chương 4. Phương pháp đề xuất

1. Chunking và biểu diễn tài liệu.
2. BM25, semantic retrieval và RRF.
3. Thiết kế Ontology và ánh xạ CSO.
4. Alias-based, semantic và hybrid concept linking.
5. Công thức Ontology score.
6. Công thức kết hợp retrieval score và Ontology score.
7. Query expansion và cơ chế kiểm soát query drift.
8. Evidence gate, sinh câu trả lời và kiểm tra citation.

### Chương 5. Cài đặt hệ thống

1. Công nghệ và môi trường thực thi.
2. Tổ chức mã nguồn.
3. API ingest, search và ask.
4. Qwen3:4b qua Ollama và phần cứng GTX 1650.
5. Kiểm thử tự động và khả năng tái lập.

### Chương 6. Thực nghiệm và đánh giá

1. Dataset, split và nguyên tắc không rò rỉ dữ liệu.
2. Baseline BM25, Semantic và Hybrid.
3. Ablation query expansion, re-ranking, kết hợp và cross-encoder.
4. Đánh giá concept linking và coverage.
5. Reasoner consistency và competency questions/SPARQL.
6. Kết quả development, validation mới và test cuối chưa xem.
7. Paired bootstrap/confidence interval.
8. Đánh giá Answer Agent, citation và natural unanswerable.
9. Human evaluation và mức đồng thuận giữa người chấm.
10. Error analysis và phân tích kết quả âm.

### Chương 7. Kết luận và hướng phát triển

1. Trả lời từng câu hỏi nghiên cứu bằng số liệu.
2. Đóng góp đạt được.
3. Hạn chế.
4. Hướng phát triển.

### Phần cuối

- Tài liệu tham khảo khoa học.
- Phụ lục SPARQL, cấu hình thực nghiệm, API và các bảng chi tiết.

## 3. Câu hỏi nghiên cứu và bằng chứng tương ứng

| Mã | Câu hỏi nghiên cứu | Thí nghiệm/bằng chứng |
|---|---|---|
| RQ1 | Ontology re-ranking có cải thiện Hybrid retrieval không? | BM25/Semantic/Hybrid/Ontology ablation, Recall@5, MRR@5, nDCG@5 và paired bootstrap |
| RQ2 | Concept linking và coverage ảnh hưởng thế nào đến Ontology re-ranking? | Alias/semantic/hybrid linking, precision/recall/F1, query/evidence coverage và error analysis |
| RQ3 | Ontology có khái quát sang paper hoặc chủ đề chưa gặp không? | Development/validation/test tách theo paper, phân tích domain shift và kết quả âm trên held-out |
| RQ4 | Evidence gate và citation verification có giảm unsupported answer không? | Answer correctness, citation support, natural unanswerable, refusal và human evaluation |

## 4. Nội dung đã có thể đưa thẳng vào báo cáo

- Kiến trúc và pipeline end-to-end.
- Mô hình Ontology, CSO mapping, class/property/instance và inverse/domain/range.
- Reasoner consistency và 10 competency questions/SPARQL.
- Retrieval baselines, ablation, held-out và phân tích query drift.
- Concept-linking metrics, coverage và error taxonomy.
- Paired bootstrap/significance artifacts.
- Agent metrics trên development, citation validation và verifier pilot.
- Cấu hình chạy, test tự động, commit và artifact tái lập.

## 5. Nội dung chưa được phép kết luận hoàn thành

- Báo cáo theo đúng mẫu hình thức của khoa: cần lại file mẫu gốc để đối chiếu chính xác.
- Validation/test cuối hoàn toàn mới nếu phương pháp tiếp tục được thay đổi.
- Tập natural unanswerable đủ lớn.
- Human evaluation bởi ít nhất hai người thật và chỉ số đồng thuận.
- Kết luận cuối cho RQ3 và RQ4 trước khi hai đánh giá trên hoàn tất.

## 6. Nguyên tắc báo cáo

- Không gọi đánh giá của các thread LLM là human evaluation.
- Không điều chỉnh tham số theo held-out đã xem.
- Không che kết quả âm hoặc chỉ chọn ví dụ có lợi.
- Mọi số liệu phải dẫn đến artifact JSON/CSV và commit tương ứng.
- Chỉ dùng exactMatch khi đã kiểm tra quan hệ tương đương; trường hợp yếu hơn dùng closeMatch.
- Related Work phải dùng công trình khoa học có thật, không dựa chủ yếu vào README hoặc GitHub.
