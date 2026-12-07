# Tổng hợp thực nghiệm cuối

Ngày tổng hợp: 07/12/2026

Tài liệu này chọn một nguồn chuẩn cho mỗi kết luận. Nó không chạy lại model và không
thay đổi cấu hình sau khi đã xem held-out.

## 1. Retrieval ablation trên QASPER thật

### Development v3 — 78 câu

| Phương pháp | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| BM25 | 0,2781 | 0,2026 | 0,2059 |
| Semantic | 0,2379 | 0,1761 | 0,1785 |
| Hybrid | 0,2991 | 0,2331 | 0,2306 |
| Hybrid + Ontology expansion | 0,2703 | 0,2274 | 0,2144 |
| Hybrid + Ontology re-ranking | 0,2991 | 0,2331 | 0,2306 |
| Hybrid + Expansion + Re-ranking | 0,2703 | 0,2274 | 0,2144 |

Sau khi mở rộng vocabulary có kiểm soát, re-ranking đạt Recall@5 0,3120,
MRR@5 0,2385 và nDCG@5 0,2371. Trọng số 0,05 được chọn chỉ trên development;
expansion tiếp tục gây query drift và bị tắt trong cấu hình khóa.

Nguồn chuẩn:

- `evaluation/qasper_train_v3/development_retrieval_results.json`
- `evaluation/qasper_train_v3/development_retrieval_after_vocabulary.json`
- `evaluation/qasper_train_v3/locked_retrieval_config_v3.json`

### Held-out v3 — 70 câu, chạy đúng một lần

| Phương pháp | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| BM25 | 0,2219 | 0,1336 | 0,1459 |
| Semantic | 0,1929 | 0,1319 | 0,1422 |
| Hybrid | **0,2629** | **0,1448** | **0,1722** |
| Hybrid + Ontology re-ranking | **0,2629** | **0,1448** | **0,1722** |
| Hybrid + Ontology expansion | 0,2356 | 0,1269 | 0,1456 |

Nguồn chuẩn: `evaluation/qasper_train_v3/heldout_result_once.json`.

Kết luận khái quát: re-ranking hòa Hybrid và expansion kém hơn. Chỉ 6/70 query
nhận được concept và 5/70 cặp query/evidence có quan hệ Ontology. Ontology có tác
động trên development nhưng coverage chưa đủ để cải thiện dữ liệu chưa thấy.

Không chạy nhánh “Expansion + Re-ranking” trên held-out sau khi đã biết expansion
gây hại; bảng ablation đầy đủ của nhánh này được giữ ở development. Không chạy lại
held-out để bổ sung một ô còn thiếu vì việc đó vi phạm giao thức one-time test.

## 2. Concept linking và taxonomy diagnostic

Development v22 gồm 40 câu QASPER thật, 37 paper, với 17 concept assignment đã khóa
trước prediction. Nhãn là Qwen3:4b review mù rồi assistant audit, không phải human gold.

| Phạm vi | Whole-query F1 | Phrase-first F1 |
|---|---:|---:|
| Toàn vocabulary | 0,5714 | 0,5789 |
| 22 concept taxonomy được gán nhãn | 0,7407 | 0,7586 |

Không có prediction–gold nào là quan hệ cha–con trực tiếp; taxonomy-aware F1 bằng
exact F1. Vì vậy chưa có bằng chứng để triển khai projection cha–con.

Nguồn chuẩn: `evaluation/qasper_taxonomy_concept_development_v22/RESULT_SUMMARY.md`.

## 3. Answer Agent development

Mẫu mở rộng gồm 50 câu answerable và 2 câu strict natural unanswerable từ 20 paper
QASPER development. Pipeline: document-scoped Hybrid + Ontology re-ranking, evidence
gate, Qwen3:4b local và citation do server kiểm soát.

| Chỉ số | Kết quả |
|---|---:|
| Answer-F1 trên 50 câu answerable | 0,314 |
| Evidence-F1 | 0,307 |
| Citation precision | 0,317 |
| Citation recall | 0,290 |
| Câu được trả lời | 40/50 |
| Unanswerable từ chối đúng | 2/2 |
| Generation error | 0 |
| Thời gian trung bình | 10,077 giây/câu |

Nguồn chuẩn:

- `QASPER_ANSWER_EVALUATION.md`
- `results/qasper_answer_evaluation_20260928T085754Z.json`

Đây là development evidence cho prototype, không phải held-out Answer Agent. Thử mở
rộng context từ 3 lên 5 chunk tăng Answer-F1 lên 0,366 nhưng làm tỷ lệ từ chối đúng
unanswerable giảm từ 2/2 xuống 1/2; vì vậy 3 chunk vẫn là mặc định an toàn.

## 4. Human evaluation có hướng dẫn — 30 câu

Hai người chấm 20 câu answerable và 10 câu natural unanswerable theo cùng rubric.
Bảy bất đồng được giữ nguyên trong nhãn gốc rồi phân xử ở artifact riêng.

| Chỉ số đồng thuận | Kết quả |
|---|---:|
| Citation exact agreement | 23/30 (76,7%) |
| Cohen’s κ citation | 0,662 |
| Quyết định exact agreement | 29/30 (96,7%) |
| Cohen’s κ quyết định | 0,927 |

Sau phân xử, 13/18 câu đã trả lời có citation trực tiếp hoặc hỗ trợ một phần
(`72,2%`); 20/30 quyết định trả lời/từ chối được chấm Đúng (`66,7%`). Trong 10
câu natural unanswerable, hệ thống từ chối 6 câu; bốn câu được trả lời đều có
citation hỗ trợ sau phân xử. Kết quả này cho thấy gold evidence QASPER có thể chưa
đầy đủ và không nên tự động gán mọi citation của câu unanswerable là không hỗ trợ.

Nguồn chuẩn:

- `evaluation/qasper_human_evaluation_v1/HUMAN_EVALUATION_REPORT.md`
- `evaluation/qasper_human_evaluation_v1/human_evaluation_summary.json`
- `evaluation/qasper_human_evaluation_v1/human_evaluation_labels_30.csv`

Vì người chấm 2 được giải thích rubric và thuật ngữ, báo cáo gọi đây là human review
có hướng dẫn nếu hai người đã trao đổi nhãn cụ thể, không tuyên bố hai lượt annotation
hoàn toàn độc lập.

## 5. Result Graph structured extraction pilot

Pilot dùng 15 context result-rich từ 5 paper mới. Một người đã rà soát đề xuất
AI trên toàn bộ 15 context; vì người chấm nhìn thấy prediction, artifact được gọi
là human-reviewed reference, không phải blind independent human gold.

| Mức đánh giá | Precision | Recall | F1 | TP | Predicted | Gold |
|---|---:|---:|---:|---:|---:|---:|
| Exact tuple | 1,000 | 0,333 | 0,500 | 5 | 5 | 15 |
| Slot micro | 1,000 | 0,339 | 0,506 | 21 | 21 | 62 |

Validator v2.3 giữ precision cao nhưng bỏ sót 10/15 tuple. Nút thắt là candidate
generation và gán vai trò Method/Model–Dataset–Metric, không phải SHACL. Một
context có cách viết metric mâu thuẫn được loại theo quy tắc bảo thủ.

Nguồn chuẩn:

- `evaluation/result_extraction_pilot_v1/run_v2_1_validated/manual_gold_human_reviewed.csv`
- `evaluation/result_extraction_pilot_v1/run_v2_3_multisentence_role_validated/HUMAN_REVIEWED_SCORE.md`
- `evaluation/result_extraction_pilot_v1/run_v2_3_multisentence_role_validated/human_reviewed_score.json`

## 6. Kết luận dùng trong báo cáo

1. Pipeline Ontology-aware RAG và Agent đã được triển khai end-to-end trên dữ liệu thật.
2. Ontology re-ranking tạo cải thiện nhỏ trên development nhưng không vượt Hybrid trên
   held-out; nguyên nhân chính là concept coverage thấp trên chủ đề chưa thấy.
3. Query expansion gây query drift trong cả development và held-out nên không được bật
   mặc định.
4. Agent sinh được câu trả lời có citation và biết từ chối khi evidence yếu, nhưng
   retrieval/evidence selection vẫn là giới hạn chính.
5. Đóng góp phù hợp của đồ án là kiến trúc có thể kiểm chứng, mô hình Ontology/CSO,
   ablation tách thành phần và phân tích failure mode; không tuyên bố Ontology luôn cải
   thiện RAG.

## 7. Giới hạn

- Concept-label development chưa phải human gold chính thức.
- Human evaluation mới có 10 natural unanswerable và 30 câu tổng cộng; đây vẫn là
  pilot có hướng dẫn, chưa phải nghiên cứu người dùng quy mô lớn.
- Answer Agent chưa có held-out cuối riêng; kết quả 52 case chỉ dùng cho prototype.
- QASPER gold evidence có thể không đầy đủ và token F1 không đo hết đúng nghĩa.
- Result extraction mới được human-review trên 15 context result-rich và người
  chấm đã thấy đề xuất AI; chưa phải blind independent annotation.

