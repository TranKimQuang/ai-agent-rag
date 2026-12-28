# Tổng hợp thực nghiệm cuối

Ngày tổng hợp: mốc khóa kỹ thuật 27/12/2026 (kế thừa mốc báo cáo 24/12/2026)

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

## 8. Final unseen test đã khóa (04/11/2026)

20 paper, 1.039 chunk, 28 câu có nhãn bằng chứng. Chạy một lần tại commit `e11124f`.

| Phương pháp | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| Hybrid | 0,4286 | 0,3286 | 0,3303 |
| Ontology cố định | 0,4286 | 0,3315 | 0,3318 |
| Selective Ontology | 0,4286 | 0,3315 | 0,3318 |

Gate 0,85 và trọng số 0,05 được khóa trên validation. Gate bật 2/28: một câu
tăng hạng gold từ 4 lên 3, một câu vẫn ngoài Top-5. Trong 26 ca không bật,
22 thiếu concept, 2 thiếu quan hệ và 2 liên kết yếu/mơ hồ. Result Graph có
đường dẫn RDF cho 3/9 câu result-centric nhưng 0/9 có gold evidence qua đường dẫn
trong Top-5; Hybrid + Result Graph Recall@5 0,2222 so với Hybrid 0,2778.

Nguồn: `evaluation/qasper_selective_protocol_v1/final_test/FINAL_TEST_SUMMARY.md`
và `evaluation/qasper_selective_protocol_v1/posthoc_analysis/`.

## 9. Đối chứng claim-level độc lập

20 câu từ 20 paper riêng, 14 answerable và 6 QASPER unanswerable. End-to-end
Answer F1 0,261, Evidence F1 0,300, trung bình 8,75 giây/câu. Chỉ 5/20 câu
đi tới bước so sánh verifier. Trong phép thử kiểm soát dùng chung câu trả lời
đã khóa và evidence, whole-answer chấp nhận 3/18, claim-level runtime 11/18.
Thời gian trung bình verifier tương ứng 5,78 và 9,87 giây.

Chấm tay: đúng nghiêm ngặt 8/20 (40%), đúng hoặc thiếu một phần 12/20 (60%),
citation trực tiếp 8/20 (40%), trực tiếp hoặc một phần 13/20 (65%), quyết định
phù hợp 15/20 (75%). Chấp nhận claim không tự chứng minh đáp án đầy đủ hoặc
đúng trọng tâm. Kết quả độc lập này cập nhật giới hạn ở mục 7: đã có đánh giá
bổ sung riêng sau prototype 52 câu; hai thí nghiệm dùng tập và giao thức khác nhau.

Nguồn chuẩn: `evaluation/qasper_claim_verification_independent_v2/CLAIM_VERIFICATION_COMPARISON.md` và `HUMAN_REVIEW_SUMMARY.md` cùng thư mục.

## 10. Các hướng đã thử và quyết định nghiên cứu

| Hướng | Bằng chứng và quyết định |
|---|---|
| Query expansion | Query drift trên development và held-out v3; tắt mặc định |
| Fixed/contextual re-ranking | Gain nhỏ; validation v9 giữ nguyên 78/78 thứ hạng |
| Concept-to-chunk graph, một bước | Development v10 giữ Recall@5 nhưng một câu tụt hạng |
| Graph exact-only | Development v10 sau tách threshold tăng MRR 0,3818 → 0,3851; validation v11 (73 câu) không cải thiện, một câu xấu đi |
| Generic entity-type bonus | Development v10 giảm Recall@5 0,6164 → 0,6029; loại |
| Title/abstract contextualization | Development v10 giảm Recall@5 0,6164 → 0,5390/0,4507; loại |
| Phrase-first, supervision và taxonomy | Gain cục bộ; validation v21 F1 0,1739 so với whole-query 0,1818; v22 không có lỗi lệch cha-con trực tiếp để hỗ trợ projection |
| Result Graph + extraction | Final graph không đạt gold Top-5; pilot v2.3 human-reviewed exact F1 0,500, còn thiếu 10/15 tuple |
| Selective Ontology | Giữ phương pháp chính đã khóa với tác động hạn chế, không vượt fixed re-ranking trên final |

Chi tiết lịch sử và nguồn nằm trong `PROJECT_PROGRESS.md`, các thư mục
`evaluation/qasper_document_scoped_development_v10/`,
`evaluation/qasper_query_linking_validation_v11/` và
`evaluation/qasper_phrase_linking_validation_v21/`.


## 11. Các thực nghiệm mở rộng sau mốc báo cáo (25–27/12/2026)

Các phép thử dưới đây dùng development v10 đã mở (74 câu, 20 paper, 824 chunk), hoặc các mẫu validation từ paper khác khóa trước khi chạy. Chúng được lưu để phân tích giới hạn và không thay thế final test tại mục 8. Các giá trị giữa các tập không được so sánh trực tiếp.

### 11.1. Ranking và graph fusion trên development

| Cấu hình | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| Hybrid | 0,6164 | 0,3818 | 0,4140 |
| Selective Ontology | 0,6164 | 0,3818 | 0,4140 |
| Confidence Ontology Graph | 0,6164 | 0,3818 | 0,4140 |
| Confidence Result Graph | 0,6164 | 0,3795 | 0,4130 |
| Hybrid + cross-encoder (pool 20) | 0,6455 | 0,3995 | 0,4537 |
| Hybrid + cross-encoder + Ontology | 0,6428 | 0,3901 | 0,4469 |
| Dataset-role replay | 0,6455 | 0,4025 | 0,4548 |

Confidence fusion giảm regression của graph nhưng không vượt Hybrid. Bổ sung Ontology vào cùng cross-encoder làm xấu hai câu, không cải thiện câu nào. Dataset-role cải thiện hai thứ hạng, không tăng recall. Trên validation riêng 20 paper/20 câu, cross-encoder đạt Recall/MRR/nDCG@5 `0,7092/0,6208/0,5481`, Dataset-role `0,7092/0,6458/0,5666`; chỉ một câu tăng hạng và selector còn nhầm câu hỏi về domain với câu hỏi tên dataset.

Nguồn: `evaluation/current_retrieval_development_v1/`, `confidence_graph_development_v1/`, `evidence_ranking_development_v1/`, `dataset_role_evidence_replay_v1/`, `dataset_role_evidence_validation_v1/` (đều nằm dưới `evaluation/`).

### 11.2. Candidate retrieval theo đồ thị và fact

Hai phép thử giữ 20 ứng viên Hybrid, cấp ngân sách tối đa 5 ứng viên thêm và dùng cùng MiniLM cross-encoder. Hybrid 25 là đối chứng cùng ngân sách.

| Phương pháp | Development Recall@5 | Validation riêng Recall@5 |
|---|---:|---:|
| Hybrid 25, đối chứng PPR | 0,6441 | 0,6923 |
| Passage-seeded Ontology PPR | 0,6590 | 0,6923 |
| Hybrid 25, đối chứng query-to-fact | 0,6441 | 0,5859 |
| Result facts | 0,6712 | 0,5502 |
| All facts | 0,6712 | 0,5145 |

PPR validation gồm 26 câu từ 20 paper, query-to-fact validation gồm 28 câu từ 20 paper khác. Query-to-fact có hai ca development thêm gold ngoài Hybrid 25 nhưng không thêm gold từ fact channel trên validation. Cả hai không được chọn làm mặc định.

Nguồn: `evaluation/passage_seeded_ontology_development_v1/`, `passage_seeded_ontology_validation_v1/`, `query_to_fact_development_v1/`, `query_to_fact_validation_v1/`.

### 11.3. ReLiK và Discourse Ontology

ReLiK 1.0.7 reader-only trên 40 câu taxonomy development, scope 22 concept: F1 `0,0000`, so với whole-query `0,7407` và phrase-first `0,7586`. Control entity linking hoạt động, nhưng model bỏ sót concept NLP; không tích hợp. Nguồn `evaluation/relik_concept_linking_pilot_v1/`.

Thử Discourse Ontology (10 vai trò section, heuristic) như tiền tố ngữ cảnh, giữ nguyên 25 ứng viên. BGE-base và MiniLM được chạy FP32 trên GTX 1650; MiniLM tái lập toàn bộ ranking CPU. Replay 28 câu là tập query-to-fact validation đã mở trước đó, không phải unseen test mới.

| Cấu hình | Dev Recall@5 | Replay Recall@5 | Dev MRR@5 | Replay MRR@5 |
|---|---:|---:|---:|---:|
| MiniLM | 0,6441 | 0,5859 | 0,3995 | 0,3893 |
| MiniLM + discourse | 0,6144 | 0,5085 | 0,3797 | 0,4060 |
| BGE-base | 0,5525 | 0,5986 | 0,3619 | 0,4911 |
| BGE-base + discourse | 0,5331 | 0,5629 | 0,3552 | 0,4208 |

Thêm discourse giảm Recall@5 ở cả hai model và hai tập. BGE riêng có gain MRR trên replay nhưng không ổn định. Smoke benchmark BGE 25 pair khoảng 5,58 giây CPU và 1,10 giây GPU, chỉ là một lượt đo. Nguồn `evaluation/discourse_reranking_pilot_v1/`.

## 12. Chẩn đoán nút thắt và giới hạn gold evidence

### 12.1. Oracle trên development v10

| Điều kiện | Recall@5 | Hit@5 |
|---|---:|---:|
| Hybrid 25 + MiniLM | 0,6441 | 54/74 |
| Thêm toàn bộ gold ngoài pool, giữ ranker | 0,6847 | 57/74 |
| Xếp hạng hoàn hảo trong pool hiện có | 0,9297 | 70/74 |
| Oracle ứng viên và xếp hạng | 0,9910 | 74/74 |

16/20 câu Top-5 không có gold đã có ít nhất một gold trong pool; bốn câu thiếu hoàn toàn. Oracle dùng ground-truth ID để đo giới hạn giả lập, không phải kết quả của phương pháp triển khai. Evidence ranking có dư địa lớn hơn candidate reach, nhưng chênh lệch cũng chịu ảnh hưởng bởi nhãn gold chưa đầy đủ. Nguồn `evaluation/ontology_root_cause_development_v1/`.

### 12.2. Đánh giá hỗ trợ đáp án

Audit AI-assisted 40/74 câu (20 strict misses và 20 strict hits lấy ngẫu nhiên):

| Mức hỗ trợ | Strict miss (20) | Strict hit (20) |
|---|---:|---:|
| Đủ đáp án | 7 | 11 |
| Khả năng tương đương | 1 | 2 |
| Một phần | 5 | 5 |
| Mơ hồ/cách hiểu khác | 2 | 2 |
| Không hỗ trợ | 5 | 0 |

Ước lượng phân tầng trên 74 câu: đủ đáp án 49,6%; đủ hoặc khả năng tương đương 58,2%; từ một phần trở lên 83,2%. Chỉ số ID Hit@5 là 73,0%; các phép đo khác nhau, chưa có nhãn người chấm độc lập. Trường hợp corpora, Ontology từng cứu gold ID nhưng Hybrid đã có đoạn khác liệt kê đủ ba corpora. Một số câu cần bảng, trong khi converter QASPER hiện bỏ `FLOAT SELECTED`. Giữ nguyên gold chính thức.

Nguồn: `evaluation/qasper_evidence_label_audit_v1/`, `evaluation/qasper_support_aware_audit_v1/`. Paper QASPER gốc: https://aclanthology.org/2021.naacl-main.365/.

## 13. MiniCheck reference Claim Recall

Chấm 102 câu, 231 claim được trợ lý chuyển từ reference QASPER. Dùng checkpoint MiniCheck-DeBERTa-v3-Large, ngưỡng 0,5, cùng các Top-5 đã lưu. Đây là phép đo bổ sung lấy cảm hứng từ RAGChecker, không phải human evaluation hay official Evidence-F1.

| Phương pháp | Dev macro Claim Recall | Dev đủ claim | Replay macro Claim Recall | Replay đủ claim |
|---|---:|---:|---:|---:|
| Hybrid | 0,6145 | 38/74 | — | — |
| Hybrid + Ontology cố định | 0,6145 | 38/74 | — | — |
| Hybrid + Selective Ontology | 0,6145 | 38/74 | — | — |
| Hybrid 25 + cross-encoder | 0,6185 | 40/74 | 0,7369 | 19/28 |
| Hybrid 20 + Result facts + cross-encoder | 0,6275 | 40/74 | 0,7369 | 19/28 |
| Gold paragraph (control của judge) | 0,6292 | 44/74 | 0,8690 | 23/28 |

Result-fact cải thiện đúng một câu development, thêm AS Reader và GA Reader nhưng vẫn thiếu CAS Reader. Paired delta +0,0090, 1 win/0 loss/73 ties, khoảng bootstrap theo paper 95% `[0; 0,0290]`; replay 28/28 hòa. Gold control chỉ xác nhận 132/182 claim development và 44/49 replay, cho thấy hạn chế nhãn văn bản và bộ chấm. Không tuyên bố lợi ích khái quát hay hiệu chỉnh độc lập.

Nguồn: `evaluation/minicheck_claim_recall_v1/`. MiniCheck: https://aclanthology.org/2024.emnlp-main.499/; RAGChecker: https://github.com/amazon-science/RAGChecker.

## 14. Quyết định khóa kỹ thuật

Giữ Selective Ontology gate `0,85`, trọng số `0,05` và cấu hình Answer Agent đã khóa theo thực nghiệm final. Các nhánh mở rộng là artifact nghiên cứu, không được chọn làm mặc định. Kết quả chính thức: final Recall@5 giữ 0,4286, MRR/nDCG tăng rất nhỏ; các phép thử mới không chứng minh cải thiện ổn định trên paper chưa gặp. Đóng góp gồm mô hình tri thức, kiểm soát khi sử dụng Ontology, truy hồi/giải thích evidence, Answer Agent có citation/verifier và các ablation xác định giới hạn. Không tiếp tục tuning trên các tập đã mở. Phần còn lại của đồ án là cập nhật báo cáo bàn giao, demo và chuẩn bị bảo vệ.

Kiểm tra trước khi khóa: 332 test tự động đạt; checksum của các artifact validation, claim verification và MiniCheck đã đối chiếu. Ruff đạt khi ngoại trừ script validation dataset-role có import không sử dụng, được giữ nguyên để bảo toàn hash trong manifest.

## 15. Thực nghiệm Ontology-Constrained Multi-hop GraphRAG (55 paper)

Đối chứng bổ sung đã hoàn thành trên tập độc lập 55 paper/55 câu với nhãn QASPER gốc, 45 câu có đáp án và 10 unanswerable. Cùng Hybrid-25, top-5, MiniLM gốc và Qwen3:4b local.

| Cấu hình | Recall@5 | MRR@5 | nDCG@5 | Answer F1 | Từ chối đúng |
|---|---:|---:|---:|---:|---:|
| Hybrid + CE | 0,4378 | 0,3970 | 0,3664 | 0,2647 | 7/10 |
| Selective | 0,3921 | 0,3756 | 0,3152 | 0,2868 | 9/10 |
| Decomposed | 0,4378 | 0,4026 | 0,3679 | 0,2627 | 7/10 |
| Unconstrained | 0,4378 | 0,4026 | 0,3679 | 0,2445 | 6/10 |
| Constrained | 0,4378 | 0,4026 | 0,3679 | 0,2445 | 6/10 |
| Constrained no coverage | 0,4378 | 0,4026 | 0,3679 | 0,2445 | 6/10 |

Retrieval 45 câu answerable, Answer F1 55 câu với quy ước đúng refusal = 1. Candidate Recall 0,8048, complete gold 11/45 ở Hybrid+CE và constrained, path 3/55 ở constrained; 47/55 fallback. 120 lần xử lý khác nhau, 0 lỗi thực thi. Paired F1 delta constrained minus CE -0,0201, CI95 [-0,0585;0]; không có lợi ích riêng của graph. Mean answer-stage latency 22,37s vs 25,73s. Case 1812.07023 xác nhận lỗi verifier chấp nhận sai số phân đoạn video như interval audio. Nhãn independent adjudication chưa hoàn tất; graph path correctness chưa có human gold và 7 câu bảng thiếu cell. Không tuyên bố hiệu quả mới; giữ cấu hình cũ và final test đóng băng.

Artifact: evaluation/multihop_55_comparison_v1/ và MULTIHOP_GRAPHRAG_METHOD.md. 390 kiểm thử đạt.
