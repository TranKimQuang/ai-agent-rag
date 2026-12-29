# THEO DÕI TIẾN ĐỘ ĐỒ ÁN AI AGENT + RAG

Cập nhật gần nhất: 28/12/2026 — hoàn thành đối chứng 55 câu và đồng bộ tài liệu bàn giao.

### Hướng nghiên cứu bổ sung theo phản hồi mới của giảng viên

- [x] Đọc lại email, sử dụng Graphify rà Result Graph và retriever, thiết kế `MULTIHOP_GRAPHRAG_METHOD.md`.
- [x] Triển khai prototype độc lập: đồ thị theo paper, phân rã câu hỏi, đường đi 2–3 bước có provenance, xếp hạng tập bằng chứng và ablation.
- [x] Thêm adapter Result tuple có kiểm tra quote/SHACL và bộ đọc ô số bảng PDF có locator. Chưa xác nhận coverage bảng thực tế trên paper chưa gặp.
- [x] Chuẩn bị 55 câu/55 paper mới, đóng băng lựa chọn trước mô hình. Đã hoàn thành đối chứng retrieval và Answer Agent trên nhãn QASPER gốc; chưa có nhãn adjudication độc lập.
- [x] Pilot development v1 (20 câu) chưa cải thiện; v2 (8 câu) gặp lỗi kết nối local LLM nên fallback rule. V3 (5 câu nhiều gold) gọi Qwen3:4b thành công, các biến thể graph hòa Hybrid + CE (Recall@5 0,29); phát hiện phân rã lặp nghĩa. Lưu toàn bộ kết quả, chưa chọn phương pháp.
- [x] Thêm tùy chọn candidate_budget dành riêng cho đối chứng Selective cùng pool 25; mặc định vẫn 20 với Top-5, kiểm thử bảo toàn hành vi.
- [x] Đối chứng end-to-end 55 câu theo protocol, 6 mode, Qwen3:4b cố định, 390 kiểm thử đạt.
- [ ] Review độc lập đáp án, điều kiện, citation, path correctness và table cell; kết quả âm hiện chưa đạt điều kiện tích hợp UI.
- [x] Giữ nguyên final test, held-out và runtime mặc định đã khóa.

### Chốt triển khai và kết quả thực nghiệm

- [x] Giữ cấu hình Selective Ontology và Answer Agent đã khóa; final test 28 câu giữ nguyên.
- [x] Tổng hợp đầy đủ các đối chứng hậu final, bao gồm cross-encoder, dataset-role, PPR, query-to-fact, ReLiK, Discourse/BGE, oracle, audit evidence và MiniCheck Claim Recall trong `FINAL_EXPERIMENT_SUMMARY.md` mục 11–15.
- [x] Kiểm tra 390 test tự động và các checksum của artifact đã khóa.
- [x] Kết luận: ranking là nút thắt chủ yếu trong mẫu development; ontology chưa chứng minh lợi ích khái quát ổn định. Các biến thể hậu final giữ ở phạm vi nghiên cứu.
- [x] Đồng bộ báo cáo Word/PDF, phương pháp, kết quả 55 câu và tài liệu cấu hình 4B/8B; cập nhật gói nộp ngày 28/12/2026, giữ bản sao và final test cũ.
- [x] Sửa lỗi nối dòng PDF gây ngắt cụm từ, ưu tiên citation có câu liệt kê trực tiếp; thêm xóa lịch sử theo PDF và bảng evidence path có tên dễ đọc, giữ URI RDF gốc.
- [x] 335 test tự động đạt sau cập nhật demo; kiểm tra trực tiếp bảng evidence path. Đây là sửa lỗi triển khai sau mốc khóa, không chạy lại hoặc thay đổi kết quả final.
- [ ] Bàn giao video demo và chuẩn bị bảo vệ.

Các checklist cũ phía dưới ghi lại lịch sử nghiên cứu; mục nghiên cứu còn mở được đóng theo quyết định khóa kỹ thuật này.

### Đồng bộ tài liệu và rà soát hướng nghiên cứu

- [x] Đối chiếu lịch sử graph candidate retrieval v10/v11: đã có cả exact-only
  và one-hop, kết quả validation không khái quát. Không triển khai trùng lặp.
- [x] Đồng bộ `FINAL_EXPERIMENT_SUMMARY.md`, `PROJECT_FINISH_PLAN.md`,
  `SELECTIVE_ONTOLOGY_METHOD.md` và README với kết quả cuối và trạng thái hiện hành.
- [x] Chẩn đoán oracle trên artifact development v10 (74 câu): 22 câu Hybrid
  không có gold trong Top-5, graph exact cứu 0; 4/22 có query concept, 6/22 có
  gold concept và 0/22 có quan hệ query–gold. Oracle gold concept đạt Recall@5
  0,7365 so với Hybrid 0,6164. Đây là giới hạn lạc quan dùng nhãn gold,
  không phải kết quả retriever. Xem `evaluation/qasper_document_scoped_development_v10/ONTOLOGY_ORACLE_DIAGNOSTIC.md`.
- [x] Audit định tính 16 ca thiếu gold concept: 10 câu hỏi về vai trò thực nghiệm
  hoặc thực thể riêng của paper, 2 định nghĩa/ngữ cảnh miền, 4 ethics/workflow/error
  analysis. Đây là phân loại sơ bộ của assistant, không xác nhận lỗi linker lịch sử.
  So với audit v16/v17 đã có, điểm mới là giới hạn vào ca Hybrid zero-hit.
  Xem `evaluation/qasper_document_scoped_development_v10/GOLD_CONCEPT_MISS_AUDIT.md`.
- [x] Đo candidate pool hiện tại trên development v10 với threshold lịch sử:
  Hybrid Top-20 có gold ở 68/74 câu; 16/22 câu Top-5 miss đã có gold trong
  pool, 6 câu không có. Exact/one-hop graph và Result Graph không bổ sung gold
  ngoài pool. Trong 22 ca miss, 6 có gold nối Result nhưng chỉ 1 được truy hồi
  qua Result. Xem `evaluation/qasper_document_scoped_development_v10/CANDIDATE_PATH_DIAGNOSTIC.md`.
- [ ] Phân tích sáu ca ngoài candidate pool và năm ca có Result edge nhưng
  không được truy hồi, tách lỗi extraction, matching và truncation.
- [x] Chạy baseline hiện tại trên development v10, 7 phương pháp và cùng index:
  Hybrid / Selective đều đạt Recall/MRR/nDCG@5 0,6164/0,3818/0,4140;
  gate bật 4/74 không đổi gold rank. Fixed chỉ tăng nDCG lên 0,4147;
  Ontology Graph và Result Graph giảm MRR. Hit@20 của 5 biến thể Hybrid
  cùng 69/74 với limit=20 (candidate pool mở rộng). Lưu JSON, CSV, biểu đồ
  và cấu hình tại `evaluation/current_retrieval_development_v1/`.
- [x] Thử fusion graph có bonus giới hạn 15% điểm Hybrid tối đa, nhân điểm
  graph và độ liên quan văn bản, hợp nhất đường dẫn trùng theo điểm cao nhất.
  Hai phương pháp thực nghiệm riêng đều qua kiểm thử retrieval (19 passed).
  Development v10: confidence Ontology Graph hòa Hybrid; confidence Result
  Graph đạt 0,6164/0,3795/0,4130 (Recall/MRR/nDCG@5), giảm số ca tụt hạng
  12 xuống 3 so với Result Graph cũ, nhưng chưa vượt Hybrid. Giữ mặc định.
  Artifact: `evaluation/confidence_graph_development_v1/`.
- [x] Đối chứng ranking evidence cùng pool 20 trên 74 câu v10: cross-encoder
  text-only tăng Recall/MRR/nDCG@5 từ 0,6164/0,3818/0,4140 lên
  0,6455/0,3995/0,4537. Bổ sung tín hiệu ontology/Result path có cap 0,10
  đạt 0,6428/0,3901/0,4469; so với cross-encoder riêng, 0 ca tăng gold rank,
  2 ca giảm, 72 ca giữ nguyên. Hai biến thể dùng cùng điểm cross-encoder,
  20 kiểm thử retrieval đạt. Giữ kết quả development, không chọn làm mặc định
  và không thay final test. Artifact: `evaluation/evidence_ranking_development_v1/`.
- [x] Audit hai regression dataset: model bị thưởng thay Dataset; phần Experimental
  Setup bị loại khỏi Result indexing. Thử role-aware Dataset evidence độc lập,
  chỉ dùng tên dataset từ section hoặc câu xác nhận sử dụng trong paper, tạo path
  riêng không thay Result Graph. Replay 8/74 câu target trên pool đã khóa, khớp
  cross-encoder Top-5 cũ cả 8; 66 câu còn lại giữ text-only. Recall/MRR/nDCG@5
  toàn tập 0,6455/0,4025/0,4548 so với 0,6455/0,3995/0,4537; 2 ca tăng hạng,
  0 ca xấu, không thêm gold hit Top-5. Cả 24 kiểm thử retrieval/dataset đạt.
  Hạn chế: tên dataset có thể trùng alias hoặc nhầm descriptor ngôn ngữ.
  Chưa chọn làm mặc định; cần validation paper-disjoint và audit path.
  Artifact: `evaluation/dataset_role_evidence_replay_v1/`.
- [x] Kiểm tra Dataset-role trên 20 paper mới, 20 câu, 1.027 chunk, loại
  592 paper nguồn từng xuất hiện trong artifact cũ; khóa hash trước khi chạy.
  Hybrid đạt 0,5075/0,4142/0,3680, cross-encoder 0,7092/0,6208/0,5481,
  Dataset-role 0,7092/0,6458/0,5666 (Recall/MRR/nDCG@5). So với cross-encoder,
  1 câu tăng hạng 2→1, 0 xấu, 19 giữ nguyên. Câu cải thiện hỏi domain của dataset,
  cho thấy selector còn nhầm target dataset name với thuộc tính dataset.
  Chưa đủ bằng chứng để chuyển mặc định; không tuning trên validation mới.
  Artifact: `evaluation/dataset_role_evidence_validation_v1/`.
- [ ] Đánh giá riêng độ đúng của role selector và tên/path trích xuất trên
  development hoặc tập nhãn độc lập trước khi mở rộng sang Model/Method/Metric.

### Mốc 13–24/12/2026: Hoàn thiện báo cáo trước bảo vệ

- [x] Cải thiện định tuyến Answer Agent và xử lý câu hỏi ở commit `bb74cbf`.
- [x] Hoàn thành đối chứng whole-answer và claim-level trên tập độc lập. Giữ kết quả chấm tay 20 câu theo ba tiêu chí riêng: 8/20 câu trả lời đúng, 13/20 citation hỗ trợ trực tiếp hoặc một phần và 15/20 quyết định trả lời hoặc từ chối phù hợp. Tài liệu đối chiếu nằm trong gói bàn giao, mục `02_KetQua/ClaimVerification/`.
- [x] Bổ sung vào Word/PDF công thức confidence, sáu thành phần và giả mã Selective Ontology, quy trình evidence path, hướng dẫn dùng ứng dụng và phân tích gate. Thống kê 26 ca không bật gồm 22 ca thiếu liên kết concept đủ tin cậy, 2 ca thiếu quan hệ hỗ trợ và 2 ca có liên kết yếu hoặc mơ hồ.
- [x] Bổ sung kết quả pilot Result Graph với LLM và SHACL. Trên 15 context được rà soát có hiển thị đề xuất AI, exact-tuple Precision/Recall/F1 là 1,000/0,333/0,500. Đây là rà soát có hỗ trợ, chưa phải bộ nhãn mù độc lập.
- [x] Giữ nguyên final unseen test đã khóa (20 paper, 28 câu). Recall@5 giữ ở 0,4286, MRR@5 từ 0,3286 lên 0,3315, nDCG@5 từ 0,3303 lên 0,3318. Gate bật 2/28 câu, cải thiện hạng bằng chứng chuẩn ở một câu và không làm xấu câu nào.
- [x] Cập nhật mục lục, xuất PDF từ Word và đóng lại ZIP bàn giao gồm Word/PDF, OWL, kết quả thực nghiệm và link mã nguồn. Đã đối chiếu checksum với các tệp trong ZIP.
- [ ] Quay video demo. Kịch bản đã có: tải và lập chỉ mục PDF, thử các chế độ truy hồi, minh họa gate bật/tắt, mở evidence path và citation đúng trang, thử một câu thiếu bằng chứng.
- [ ] Rà lần cuối phần trình bày theo email ngày 02/12: bảng CI 95%, quan hệ và điểm trước–sau của hai ca gate bật, ví dụ SPARQL có đầu ra, độ đồng thuận và số liệu đối chứng verifier. Kiểm tra tài liệu tham khảo, cấu hình demo so với README và quyền mở repo. Không dùng final test để tinh chỉnh.

### Mới nhất: Ổn định API và hoàn thiện giao diện Answer Agent

- [x] Chuyển 9 kiểm thử API khỏi `TestClient` đồng bộ sang HTTPX
  `AsyncClient` + `ASGITransport`; dùng chung fixture ASGI và khóa AnyIO về backend
  `asyncio` đúng với runtime của ứng dụng.
- [x] Hoàn thiện giao diện Answer Agent với quyết định evidence/Ontology gate,
  citation, evidence path, trace xử lý và liên kết mở đúng trang PDF nguồn.
- [x] Chạy lại toàn bộ bộ kiểm thử trong thư mục tạm thuộc workspace: `241 passed`
  trong 31,75 giây; Ruff, JavaScript syntax và `git diff --check` đều đạt.
- [x] Không còn từ chối toàn bộ đáp án chỉ vì một claim lỗi: sau bước sửa claim,
  Agent loại riêng claim không được hỗ trợ và dựng lại answer/citation từ các claim
  đã xác minh; vẫn từ chối nếu không còn claim hợp lệ. Kiểm tra Qwen3:8b thật với
  câu hỏi vai trò RRF đã loại 1 claim quá mức, giữ 2 claim trực tiếp từ trang 3 và
  trả lời thành công. Sau khi chỉ sửa claim khi không còn claim hợp lệ nào, cùng
  câu hỏi giảm từ 149,48 xuống 122,08 giây (nhanh hơn khoảng 18,3%) mà giữ nguyên
  hai claim và hai citation trực tiếp.
- [x] So sánh cố định Qwen3:4b và Qwen3:8b trên cùng PDF/pipeline: 4B từ chối
  sai 3/3 câu có đáp án, trong khi 8B trả đúng 3/3 với citation trực tiếp; cả
  hai từ chối đúng 1/1 câu không có bằng chứng. Chọn 8B làm mặc định cho demo
  chất lượng cao; 4B còn là tùy chọn qua `OLLAMA_MODEL` để kiểm tra nhanh.
  Trên GTX 1650 4 GB, ba câu trả lời của 8B mất 68,60-86,84 giây và câu từ
  chối mất 30,44 giây; đây là đánh đổi chất lượng/độ trễ cần nêu khi demo.
- [x] Xác nhận lỗi treo trước đó thuộc cơ chế client kiểm thử/môi trường thực thi,
  không phải lỗi khởi động model hoặc lỗi endpoint của ứng dụng.
- [x] Cải thiện runtime Answer Agent sau kiểm tra giao diện: dùng Qwen3 local
  + claim-level verifier; câu hỏi liệt kê phải có evidence nêu trực tiếp
  các mục; làm sạch ngắt đoạn PDF và đổi nhãn confidence thành độ mạnh bằng chứng.
- [x] Với câu hỏi cấu trúc taxonomy, truy hồi từng concept con qua cạnh `narrower`
  trực tiếp và sinh đáp án xác định từ Ontology thay vì để LLM đoán danh sách;
  kiểm tra thật trả đúng Hybrid Search, Keyword Search và Semantic Search kèm
  citation PDF ở các trang 1, 2 và 3.
- [x] Với câu hỏi quan hệ kết hợp có câu evidence nêu trực tiếp, trích xuất mệnh đề
  xác định thay vì phụ thuộc vào verdict tự mâu thuẫn của LLM; kiểm tra thật câu
  Hybrid Search trả đúng BM25 + Semantic Search với citation trang 3.
- [x] Evidence Gate chuyển các ca heuristic yếu nhưng còn candidate sang kiểm tra
  sâu top-5 và có bước sửa claim/citation trong phạm vi cùng chunk; không còn bắt
  buộc mọi câu phải link được Ontology mới được sinh đáp án. Kiểm thử cho cơ chế
  hai tầng đã đạt, nhưng Qwen3:4b thực tế vẫn quá cứng với đối sánh nhãn kỹ thuật
  và mô tả chức năng; chưa tuyên bố đã giải quyết chất lượng end-to-end.

### Mới nhất: Khóa phạm vi và chuẩn bị đóng mốc báo cáo

- [x] Tạo `PROJECT_FINISH_PLAN.md` và `FINAL_EXPERIMENT_SUMMARY.md`; dừng tạo thêm
  dataset/linker thiếu giả thuyết mới và không chạy lại held-out đã mở.
- [x] Chọn năm ví dụ định tính từ QASPER validation v7: ba ca re-ranking cải thiện
  gold rank và hai ca làm xấu/rơi khỏi top 5; ghi rõ đây là diagnostic, không tuning.
- [x] Đồng bộ Google Docs báo cáo với kết quả held-out v3, Answer Agent 52 case,
  taxonomy diagnostic và kế hoạch hoàn thành.
- [x] Kiểm tra toàn bộ: 205 test passed trong 36,59 giây; Ruff passed. Còn một cảnh
  báo deprecation Starlette/httpx không ảnh hưởng kết quả.
- [x] Tạo và push tag `ontology-agent-report-v2` cho mốc báo cáo đã kiểm thử.

### Mới nhất: Taxonomy-focused development v22

- [x] Tạo bộ chọn mẫu cân bằng theo concept tham gia quan hệ `skos:broader`; alias và
  semantic candidate chỉ dùng để lập hàng đợi review, không tự trở thành gold label.
- [x] Tạo development v22 gồm 37 paper/1.858 chunk/40 câu thật, phủ 15 concept strata;
  tối đa 5 ứng viên mỗi concept. Loại 255 paper validation/final/held-out và 1.480
  question ID đã dùng; overlap với paper được bảo vệ bằng 0.
- [x] Xuất gói gán nhãn mù, catalog, selection strata, manifest/hash và ghi rõ selection
  bias: đây là tập development chẩn đoán, không phải benchmark tổng quát.
- [x] Qwen3:4b review mù đủ 40 câu; audit phát hiện reviewer suy topic từ evidence nên
  điều chỉnh từ 37 xuống 17 câu dương/23 `NONE`. Đã khóa 17 assignment trước prediction;
  ghi rõ đây là LLM review + assistant audit, không phải human gold.
- [x] Chạy cấu hình cố định đúng một lần sau commit khóa nhãn: whole-query F1 0,5714,
  phrase-first F1 0,5789 trên toàn vocabulary. Khi giới hạn theo 22 concept taxonomy
  được gán nhãn, F1 lần lượt 0,7407 và 0,7586; 8/9 assignment ngoài scope được báo cáo
  riêng thay vì tính sai thành false positive.
- [x] Taxonomy-aware F1 trùng exact F1 vì không có prediction–gold nào là quan hệ
  cha-con trực tiếp. Kết quả âm được giữ nguyên: chưa có bằng chứng để triển khai
  projection; nút thắt v22 là recall/disambiguation. Không tuning theo v19/v21 và
  final test vẫn niêm phong.

### Mới nhất: Đánh giá concept linking theo phân cấp Ontology

- [x] Giữ nguyên exact Precision/Recall/F1 và bổ sung chỉ số chẩn đoán taxonomy-aware
  trên development v18+v20; chỉ quan hệ `skos:broader` cha-con trực tiếp được 0,5 điểm,
  ghép một-một để không cộng trùng và không dùng quan hệ bắc cầu quá rộng.
- [x] Whole-query tăng từ exact F1 0,5000 lên taxonomy-aware F1 0,5417; phrase-first
  tăng từ 0,5556 lên 0,5926. Hai trường hợp lệch mức khái quát được xác định:
  `SemanticRoleInduction`/`NaturalLanguageProcessing` và
  `MachineReadingComprehension`/`QuestionAnswering`.
- [x] Lưu đầy đủ JSON và báo cáo Markdown; không dùng chỉ số này để thay exact F1,
  không tuning theo validation v19/v21 và final test vẫn niêm phong.
- [x] Đã khóa nhãn và chạy prediction cố định trên v22. Không xuất hiện lệch cha-con;
  vì vậy không tiếp tục cơ chế projection trên bằng chứng hiện tại.

### Mới nhất: Phrase-first concept-linking candidate v20

- [x] Tạo development v20 từ 30 paper/1.694 chunk/43 câu, overlap 0 với 375 paper
  trước; reviewer độc lập gán 17 câu dương/26 `NONE`, tổng 19 assignment.
- [x] Baseline v20 tốt nhất chỉ F1 0,3846. Gộp v18+v20 thành 98 câu/55 paper:
  supervised OOF đạt F1 0,5000, không vượt Hybrid whole-query F1 0,5200.
- [x] Phrase-first 0,65, margin 0,03 cải thiện nhất quán: v18 F1 0,6364 -> 0,6667,
  v20 F1 0,3846 -> 0,4444; toàn bộ 98 câu đạt Precision 0,7500, Recall 0,4412,
  F1 0,5556. Đã khóa candidate trước validation mới.
- [x] Validation v21 mới 30 paper/49 câu, overlap 0 với 405 paper trước. Phrase-first
  chạy đúng một lần nhưng không khái quát: F1 0,1739, thấp hơn whole-query 0,1818;
  recall cùng 0,1000. Candidate bị loại, không tuning theo v21, final test vẫn niêm phong.
- [x] Dừng chuỗi validation QASPER ngẫu nhiên; chuyển sang chẩn đoán phân cấp và thiết kế
  tập concept trọng tâm có đủ ví dụ dương trước khi thử model mới.

### Concept-linking validation v19

- [x] Đối chiếu 112 nhãn bằng reviewer độc lập và phân xử 20 bất đồng: nhãn cuối có
  25 câu dương/87 câu `NONE`; agreement trước phân xử là 0,8214.
- [x] Thu hẹp alias quá rộng trên development selection: Hybrid 0,55 tăng F1 từ 0,6000
  lên 0,7200, precision 0,9000, recall 0,6000 và exact match 0,8727. Không chạy lại
  57 câu internal verification đã mở.
- [x] Tạo validation v19 hoàn toàn mới: 20 paper/1.029 chunk/72 câu, overlap 0 với
  355 paper từng dùng. Đã sinh packet gán nhãn mù và catalog; prediction chưa chạy,
  final test vẫn niêm phong.
- [x] Hoàn tất nhãn độc lập v19 (19 dương/53 `NONE`), khóa ở commit `bc7ec27` rồi chạy
  Hybrid 0,55 đúng một lần: Precision 0,7273, Recall 0,4000, F1 0,5161, exact match
  0,7917. Không tuning theo v19; final test vẫn niêm phong.

### Concept-linking supervision v17

- [x] Tạo công cụ audit tổng quát phân loại lỗi query/evidence, sinh Top-5 semantic
  proposal cho cả hai phía và xuất JSON/Markdown/CSV có hàng đợi review.
- [x] Audit validation v16 chỉ để mô tả: 38/77 thiếu concept cả hai phía, 20 thiếu query,
  14 thiếu evidence, 2 thiếu quan hệ/phù hợp và 3 có quan hệ hữu ích. Không dùng nhãn
  validation này để tuning hoặc chạy lại v16.
- [x] Tạo development v17 riêng: 30 paper/1.483 chunk/112 câu, overlap 0 với 325 paper
  đã dùng trước. Pool này được phép gán nhãn và phát triển concept linking.
- [x] Baseline v17: query coverage 30/112, evidence coverage 57/112, quan hệ hữu ích
  7/112. Hàng đợi gồm 11 thiếu quan hệ/query mismatch, 39 thiếu query, 12 thiếu evidence,
  43 thiếu cả hai và 7 case hữu ích cần xác minh.
- [x] Sinh `concept_labeling_review.csv`; 25 câu có semantic candidate liên hệ được với
  concept evidence và được ưu tiên review, 55 câu cần rà concept evidence trước.
- [x] Thử reviewer Qwen3:4b local trên đủ 25 câu ưu tiên với structured output và
  candidate constraint. Kết quả 8 exact/2 related/6 none/9 uncertain; 7 câu bị loại
  concept ngoài danh sách. Spot-check cho thấy model vẫn gán topic quá rộng cho câu hỏi
  chung chung. Cổng surface-form bảo thủ chỉ xác nhận 3/25 query có concept trực tiếp;
  toàn bộ vẫn để `auto_promote_to_gold=false`, không đưa tự động vào gold label.
- [x] Tiền kiểm bảo thủ 25 câu ưu tiên thành seed development: 6 câu dương/19 câu âm,
  có ghi lý do và trạng thái `assistant_pre_review`. Trước sửa, Alias F1 0,000 và
  Semantic/Hybrid tốt nhất chỉ đạt F1 0,100.
- [x] Chỉ bổ sung alias có bằng chứng lặp lại `embedding/embeddings` cho WordEmbedding.
  Sau sửa, Alias/Hybrid đạt Precision 1,000, Recall 0,500, F1 0,667 và exact match 0,880;
  phrase-first F1 0,600 do thêm false positive. Ba nhãn dương chỉ có một ví dụ vẫn để mở,
  không tiếp tục thêm alias theo từng câu.
- [x] Quét 87 câu development còn lại tìm được bằng chứng lặp lại cho
  `bilingual/multilingual models` và `paired/parallel corpus`; bổ sung synonym tương ứng
  cho MultilingualNaturalLanguageProcessing và ParallelCorpus. Seed 25 câu tăng lên
  Precision 1,000, Recall 0,833, F1 0,909, exact match 0,960; chỉ còn bỏ sót một
  `NeuralNetwork` không có ví dụ lặp lại. Đây vẫn là pre-review development, chưa dùng làm
  validation chính thức.
- [x] Tiền kiểm batch 2 gồm 30 câu (16 nhãn dương/14 câu âm), sau đó gộp với batch 1
  thành 55 câu/22 nhãn dương. Sweep chung chọn Hybrid threshold 0,55: Precision 1,000,
  Recall 0,682, F1 0,811, exact match 0,873. Phrase-first đạt Recall 0,818 nhưng Precision
  chỉ 0,643 và F1 0,720, nên chưa dùng mặc định. Giữ ngưỡng 0,55 và tiếp tục review
  development trước validation mới.
- [x] Khóa Hybrid threshold 0,55 ở commit `d1d49c4` rồi gán nhãn trước và chạy đúng một
  lần trên 57 câu development dự trữ (10 nhãn dương). Internal verification thất bại:
  Alias/Semantic/Hybrid đều Precision=Recall=F1=0; Hybrid exact match 0,737. Không sửa
  alias, threshold hoặc ontology theo tập này và chưa mở validation mới. Kết quả 55 câu
  trước không khái quát; bước bắt buộc tiếp theo là xác nhận nhãn pre-review và phát triển
  linker mới trên selection development khác.
- [x] Audit riêng 10 nhãn dương của internal verification bằng câu hỏi, evidence và định
  nghĩa ontology: giữ 7, loại 3 nhãn gán quá rộng (1 `ArgumentMining`, 2 ánh xạ BERT sang
  `BidirectionalLanguageModel`). Không chạy lại prediction hoặc tính lại exact match;
  kết luận linker thất bại trên paraphrase khó không đổi.
- [x] Audit 102 nhãn còn lại: giữ nguyên 95, sửa 7 (loại `TopicModeling` và
  `Crowdsourcing` do trùng chữ nhưng sai nghĩa; loại 2 `HumanEvaluation` đang bị tắt khỏi
  vocabulary hoạt động; thêm 3 trường hợp `MultilingualNaturalLanguageProcessing`). Toàn
  bộ 112 câu hiện có 28 câu dương/84 câu `NONE` ở trạng thái assistant-audited; chưa gọi
  là independent human gold.
- [x] Chạy lại 55 câu selection với overlay đã audit. Hybrid ngưỡng 0,55 đạt Precision
  0,933, Recall 0,700, F1 0,800 và exact match 0,873; tiếp tục là baseline tốt nhất.
- [x] Thử `cross-encoder/nli-deberta-v3-small` làm cổng xác nhận semantic candidate trên
  đúng 55 câu selection. Cấu hình tốt nhất chỉ đạt Precision 0,308, Recall 0,600,
  F1 0,407 và exact match 0,527, nên bị loại và không đưa vào pipeline. Không chạy lại
  57 câu internal verification.
- [x] Benchmark hiện từ chối ngay nếu gold label chứa concept không thuộc vocabulary
  retrieval đang hoạt động, tránh lặp lại lỗi nhãn không thể dự đoán.
- [x] Thử linker supervised bằng logistic regression trên sentence embedding, đánh giá
  5-fold tách theo 25 paper. Candidate tốt nhất chỉ bằng Alias (Precision 1,000, Recall
  0,600, F1 0,750) và kém Hybrid F1 0,800; ở ngưỡng thấp chỉ thêm false positive. Không
  đưa vào pipeline. Nút thắt hiện tại là chỉ có 20 nhãn dương/9 concept, trong đó 4
  concept chỉ xuất hiện một lần.
- [x] Tạo gói xác nhận nhãn độc lập gồm 112 câu đã che nhãn/xáo thứ tự, catalog concept
  đang hoạt động và reference key tách riêng. Reviewer chỉ nhận CSV mù và catalog; key
  được giữ lại để tính agreement và xử lý disagreement sau khi nhận kết quả.
- [x] Thêm công cụ reconciliation: kiểm tra reviewer đã điền đủ, chặn concept ngoài
  catalog/ID thiếu-trùng, tính exact và label agreement, rồi xuất danh sách disagreement.
  Reviewer LLM ở thread độc lập đã hoàn thành 112/112 câu: exact agreement 0,8214,
  label precision/recall/F1 so với audit đầu là 0,8333/0,3571/0,5000 và có 20 câu bất
  đồng. Chưa tự động hợp nhất; cần adjudication theo một policy thống nhất trước khi tạo
  gold cuối. Kết quả này là independent LLM review, không gọi là human annotation.
- [x] Reviewer LLM thứ ba phân xử đủ 20 disagreement theo policy query-first. Bộ cuối có
  25/112 câu dương; selection có 15/55, verification có 10/57. Trạng thái là
  `llm_adjudicated_not_human_gold`; không tuyên bố human gold.
- [x] Chạy lại đúng selection sau phân xử: Hybrid 0,55 ban đầu chỉ đạt Precision/Recall/F1
  0,600/0,600/0,600, cho thấy nhãn cũ ưu ái alias rộng. Loại alias chung
  `embedding(s)` và `paired corpus/corpora` nhưng giữ alias subtype rõ. Hybrid 0,55 tăng
  lên Precision 0,900, Recall 0,600, F1 0,720, exact match 0,873. Không chạy lại 57 câu
  verification và không thêm alias BERT từ phần đã khóa.

### Mới nhất: Validation v16 loại document-topic prior

- [x] Khóa code ở commit `38ccd4e`, tạo validation mới 20 paper/1.494 chunk/77 câu;
  overlap 0 với 305 paper đã dùng trước và giữ final-test v4 đóng.
- [x] Chạy đúng một lần candidate re-ranking-only. Hybrid đạt Recall@5/MRR@5/nDCG@5
  `0,5569/0,4035/0,4066`; document-topic prior đạt `0,5580/0,4004/0,4045`.
- [x] Candidate cứu/cải thiện 3 câu nhưng làm xấu/mất 4 câu. Bootstrap 10.000 mẫu không
  có ý nghĩa thống kê (MRR p=0,8135; nDCG p=0,8373), nên candidate bị loại và không
  được tuning lại theo validation này.
- [x] Coverage v16: 19/77 query có concept, 25/77 gold evidence có concept và chỉ 3/77
  cặp query-gold có quan hệ. Nút thắt là độ chính xác/độ phủ của quan hệ Ontology có ích,
  không phải thiếu thêm prior heuristic.

### Mới nhất: Document-topic prior cho Ontology scoring

- [x] Bổ sung document-aware query linking: hồ sơ concept được lập trong đúng paper,
  exact alias giữ nguyên, semantic candidate được thưởng/phạt bằng tham số cấu hình.
- [x] Thử đối chứng trên development v10 (20 paper/824 chunk/74 câu), không mở lại
  validation v13 hoặc final-test. Bản lấy ba chunk đầu làm query coverage giảm 17/74
  xuống 13/74 và làm chất lượng retrieval giảm; candidate này bị loại.
- [x] Thử hồ sơ toàn bài. Expansion tiếp tục query drift và bản kết hợp giảm điểm; không
  chọn. Riêng re-ranking giữ Recall@5 0,6164, tăng MRR@5 từ 0,3818 lên 0,3840 và
  nDCG@5 từ 0,4140 lên 0,4158 (2 câu tốt hơn, 1 câu xấu hơn).
- [x] Paired bootstrap 10.000 mẫu cho re-ranking toàn bài chưa có ý nghĩa thống kê:
  MRR p=0,6485, nDCG p=0,6517; tính năng tiếp tục tắt mặc định và chưa được đưa vào
  pipeline chính. Artifact được lưu ở `evaluation/qasper_document_topic_development_v15/`.

### Mới nhất: Phrase-first query concept linking

- [x] Xác định lại nút thắt sau validation v11: chỉ 9/73 câu hỏi có concept và graph
  retrieval không khái quát; vì vậy chưa tăng graph weight hoặc mở rộng vocabulary.
- [x] Bổ sung candidate linker theo hai tầng nhẹ: giữ exact alias, tách các cụm nội dung
  nhiều từ, lấy Top-2 semantic concept cho mỗi cụm, kiểm tra threshold và khoảng cách
  Top-1/Top-2 trước khi chấp nhận.
- [x] Thêm điều kiện semantic concept bổ sung phải cao hơn threshold thường 0,05 khi câu
  hỏi đã có exact alias, nhằm hạn chế query drift từ các concept rộng.
- [x] Trên bộ nhãn concept-linking development 16 câu, baseline Hybrid đạt precision
  0,8000, recall 0,8889, F1 0,8421 và exact match 0,8125; phrase-first đạt đồng đều
  0,9444/0,9444/0,9444 và exact match 0,8750.
- [x] Candidate tìm thêm đúng `ArgumentMining` và loại semantic noise quanh câu hỏi
  `RecurrentNeuralNetwork`. Kết quả và từng dự đoán được lưu tại
  `evaluation/qasper_phrase_linking_development_v12/`.
- [x] Đã khóa candidate và chạy đúng một lần validation v13 mới: 20 paper/1.184 chunk/
  76 câu, overlap 0 với 285 paper trước. Hybrid Recall@5/MRR@5/nDCG@5 là
  0,4451/0,3371/0,3300; Phrase-first + Expansion + Re-ranking đạt
  **0,4692/0,3513/0,3456**.
- [x] Coverage trên validation mới: 18/76 query có concept, 33/76 gold evidence có
  concept và 9/76 cặp query-gold có quan hệ. Re-ranking riêng cải thiện 1 câu, không
  làm xấu câu nào; bản kết hợp cải thiện/cứu 5 nhưng làm xấu/mất 2.
- [x] Paired bootstrap 10.000 mẫu cho bản kết hợp có chênh Recall@5 +0,0241,
  MRR@5 +0,0143 và nDCG@5 +0,0157 nhưng CI 95% vẫn chứa 0. Ghi nhận hướng cải thiện,
  chưa tuyên bố ý nghĩa thống kê và chưa mở final-test.
- [x] Bật đúng candidate đã validation cho server demo: query threshold 0,55,
  phrase-first, margin 0,03 và secondary threshold delta 0,05.
- [x] Rà 7 câu đổi gold rank cho thấy 3 liên kết đúng (`LanguageModel`, CNN,
  `Crowdsourcing`) và 3 cảnh báo query drift/vocabulary gap: coreference bị gán nhầm
  `CooccurrenceMatrix`, active learning bị gán `TransferLearning`, và NMT bị mở rộng thêm
  `PhraseBasedMachineTranslation`. Không tuning lại theo validation; lưu audit để thiết kế
  cross-encoder trên development/nhãn mới.
- [x] Thử cross-encoder `ms-marco-MiniLM-L6-v2` để re-rank Top-5 concept trên bộ nhãn
  development. Cấu hình tốt nhất chỉ bằng phrase-first (precision/recall/F1 0,9444,
  exact match 0,875); threshold cao hơn làm giảm recall. Đã loại candidate khỏi pipeline,
  giữ hạ tầng pair-scoring để thử model entity-linking/NLI phù hợp hơn trong tương lai.
- [x] Audit phrase-first trên document-scoped development v10: coverage tăng 10/74 ->
  17/74 nhưng query-gold relation giữ 4/74; 6/7 link mới không được gold evidence hỗ trợ.
  Kết luận bước tiếp theo là paper-topic/context prior để tăng precision, không tiếp tục
  tối ưu coverage hoặc thêm vocabulary trực tiếp từ validation.

### Mới nhất: Audit và sửa precision cho Result-centric scoring v2

- [x] Review thủ công toàn bộ 52 Result development ban đầu; lưu nhãn tái tạo được theo
  từng role trong `result_context_review.json`, không dùng final-test.
- [x] Audit ban đầu: 32 Result đúng phạm vi, 15 non-result, 4 prior-work và 1 mơ hồ;
  precision Result 62,75% khi bỏ dòng mơ hồ.
- [x] Siết bộ lọc section/scope, chỉ nhận metric value trong cùng câu có metric, bổ sung
  AUC/ERR/H@k và sửa phân loại kiến trúc BLSTM/LSTM/CNN/RNN/BERT/GPT/Transformer/LR.
- [x] Hậu sửa còn 39 Result: 38 đúng phạm vi, 1 mơ hồ và 0 dòng đã xác nhận sai.
  Precision role: Method 100%, Model 100%, Dataset 94,44%, Metric 100%, Value 100%.
- [x] Benchmark development 74 câu hậu sửa tại weight 0,30: Recall@5 0,3027 -> 0,3297,
  MRR@5 0,2074 -> 0,2182 và nDCG@5 0,2113 -> 0,2302; 2 câu được cứu vào top 5,
  không mất câu nào.
- [x] Giữ snapshot trước/hậu sửa và báo cáo tại `evaluation/qasper_protocol_v4/`.
- [x] Đã chạy validation mới từ paper chưa từng quan sát; final-test vẫn chưa chạy.
- [x] Đã chuẩn bị validation v5 độc lập gồm 20 paper, 1.109 chunk và 75 câu hỏi; loại
  145 paper từ toàn bộ chín split cũ, overlap bằng 0. Sau lần chạy đã khóa, trạng thái
  manifest là `evaluated_once`; final-test v4 vẫn sealed.
- [x] Đã khóa/commit code và weight candidates trước khi chạy validation v5.
- [x] Đã commit/push cấu hình trước validation tại commit `65ae6f7`.
- [x] Đã chạy validation v5 đúng một lần trên 75 câu: Hybrid Recall@5 0,2333,
  MRR@5 0,1693, nDCG@5 0,1699; Result re-ranking weight 0,20 đạt tương ứng
  0,2533, 0,1804 và 0,1848.
- [x] Validation có 3 câu tăng hạng, 2 câu được cứu vào top 5, 2 câu giảm hạng và
  không mất câu nào; query expansion tiếp tục làm giảm kết quả.
- [x] Khóa weight 0,20, tắt query expansion trong `locked_result_context_config.json`;
  final-test v4 vẫn `sealed_not_evaluated`.
- [x] Review độc lập toàn bộ 29 Result validation: 15 đúng phạm vi, 14 non-result,
  precision instance 51,72%. Precision role: Method 75,00%, Model 89,66%, Dataset
  86,67%, Metric 100,00%, Value 75,00%.
- [x] Lưu nhãn từng dòng, CSV hậu review, summary và báo cáo tại
  `evaluation/qasper_result_validation_v5/`; giữ nguyên snapshot pending và không dùng
  audit này để tuning lại validation v5.
- [x] Chưa chạy final-test v4; đã tạo development split paper-disjoint mới để sửa khả
  năng phân biệt kết quả quan sát với setup/method/metric definition.
- [x] Đã tạo development v6 mới gồm 20 paper, 1.044 chunk và 69 câu hỏi; loại 165 paper
  từng dùng trước đây, bao gồm validation v5, overlap bằng 0.
- [x] Đã chạy bộ trích xuất hiện tại trên development v6 và xuất 44 Result thô vào
  `evaluation/qasper_result_development_v6/result_context_audit_pending.csv`.
- [x] Review 44 Result development v6: 30 đúng phạm vi, 7 non-result, 7 prior-work;
  precision instance 68,18%. Precision role: Method 95,24%, Model 98,25%, Dataset
  56,25%, Metric 100%, Value 100%.
- [x] Lưu nhãn, CSV, summary và báo cáo audit tại
  `evaluation/qasper_result_development_v6/`; giữ nguyên snapshot pending.
- [x] Đã sửa bộ nhận diện trên development v6: giữ 30/30 Result đúng đã biết, loại
  14/14 instance sai đã biết và tìm thêm 28 ứng viên đã được review.
- [x] Hậu sửa có 58 instance, gồm 57 đúng phạm vi và 1 prior-work; precision instance
  development đạt 98,28%. Precision role: Method 100%, Model 98,25%, Dataset 77,78%,
  Metric 100%, Value 100%.
- [x] Lưu nhãn hậu sửa và summary tại `evaluation/qasper_result_development_v6/`;
  validation v5 không được dùng lại và final-test v4 vẫn sealed.
- [x] Khóa/commit code hậu sửa, sau đó tạo validation v7 paper-disjoint với toàn bộ split
  đã dùng và chạy đúng một lần để kiểm tra khả năng khái quát hóa.
- [x] Đã khóa bộ nhận diện hậu sửa tại commit `633724e`.
- [x] Đã chuẩn bị validation v7 gồm 20 paper, 1.314 chunk và 76 câu hỏi; loại 185 paper
  từng dùng, overlap bằng 0, trạng thái `prepared_not_evaluated`.
- [x] Commit dataset/manifest/cấu hình khóa của validation v7, sau đó chạy Result
  extraction đúng một lần và review toàn bộ instance; không tuning lại trên v7.
- [x] Đã commit protocol validation v7 tại `bec2d4a`, chạy extraction đúng một lần và
  review toàn bộ 88 instance.
- [x] Validation v7 có 80 Result đúng, 5 non-result và 3 prior-work; precision instance
  90,91%. Precision role: Method 93,75%, Model 78,79%, Dataset 100%, Metric 98,88%,
  Value 98,92%.
- [x] Ghi nhận `QA` là nguồn chính của lỗi Model role (10/14 lỗi), cùng `AI`, `VTE`,
  `For`, `NER-specific`; không sửa rule theo validation v7.
- [ ] Bước tiếp theo: quyết định giữ cấu hình 90,91% để tiếp tục benchmark retrieval,
  hoặc tạo development v8 mới nếu muốn cải thiện Model role trước khi đánh giá tiếp.

### Result-centric knowledge graph và relation scoring v2 (trước audit)

- [x] Khi ingest, mỗi chunk có bằng chứng thực nghiệm phù hợp được mô hình hóa thành
  `Paper -> hasResult -> Result -> hasEvidence -> Chunk` thay vì chỉ gắn concept rời rạc.
- [x] Result liên kết có phạm vi theo đúng paper/chunk với `resultUsesMethod`,
  `resultUsesModel`, `resultUsesDataset`, `measuredBy` và `metricValue`.
- [x] Không thêm vocabulary toàn cục. Tên Model/Dataset/Metric chưa có trong Ontology được
  tạo thành paper-scoped entity, chỉ dùng trong paper tương ứng và không tham gia query expansion.
- [x] Thêm bộ lọc các nhãn chung/false positive như `The model`, `This model`,
  `Neural model`; giữ các tên cụ thể như `BLSTM-CNN-CRF`, `MultiWOZ`, `BLEU`.
- [x] Trên development 1.019 chunk, tạo 52 Result với 21 Method, 56 Model,
  20 Dataset, 49 Metric và 20 Value links sau lọc.
- [x] Development 74 câu tại weight 0,30: Recall@5 tăng 0,3027 -> 0,3162,
  MRR@5 0,2074 -> 0,2137 và nDCG@5 0,2113 -> 0,2235; 2 câu tốt hơn,
  1 câu được cứu vào top 5, 1 câu xấu đi và không mất câu nào khỏi top 5.
- [x] Công cụ benchmark nhận `--ontology-weight` để xuất đầy đủ rank changes cho cấu hình
  Result-centric đã chọn trên development.
- [x] Lưu artifact tại `evaluation/qasper_protocol_v4/result_context_development.json`,
  `result_context_development_weight_030/` và `RESULT_CONTEXT_REPORT.md`.
- [x] Xuất 52 dòng Result kèm text, role và cột review tại
  `evaluation/qasper_protocol_v4/result_context_audit.csv`; bộ lọc tự động không còn nhãn
  model chung đã biết, nhưng toàn bộ dòng vẫn để `pending` để không giả lập đánh giá thủ công.
- [x] Audit thủ công paper-scoped entity đã hoàn thành; validation/final-test chưa chạy.

### Mới nhất: Context-aware Ontology scoring v1

- [x] Không thêm vocabulary mới; thay điểm relation cố định bằng điểm có xét loại thực thể
  câu hỏi yêu cầu, explicit mention trong query/passage và độ đặc hiệu của concept trong graph.
- [x] Đổi phép hợp nhất từ nội suy độc lập sang bonus nhân theo điểm RRF đã chuẩn hóa. Nhờ đó
  passage retrieval yếu không thể vượt lên chỉ vì chứa một concept rộng.
- [x] Thêm kiểm thử cho type intent, explicit/semantic-only evidence và tích hợp re-ranking.
- [x] Trên development 74 câu, weight 0,10 giữ Recall@5 0,3027, tăng MRR@5
  0,2074 -> 0,2200 và nDCG@5 0,2113 -> 0,2211; 2 câu tốt hơn, không có câu xấu đi.
- [x] Weight 0,40 đạt nDCG@5 0,2202 và Recall@5 0,3054 nhưng có 1 câu xấu đi, nên không
  chọn chỉ dựa trên development.
- [x] Trên validation 35 câu, toàn bộ weight 0,00-1,00 đều hòa Hybrid và không đổi hạng.
  Vì vậy tiếp tục chọn Hybrid/weight 0,0; final-test vẫn `sealed_not_evaluated`.
- [x] Lưu đầy đủ kết quả và quyết định tại
  `evaluation/qasper_protocol_v4/CONTEXT_SCORING_REPORT.md`,
  `context_scoring_development.json` và `context_scoring_validation.json`.
- [ ] Bước nghiên cứu tiếp theo: mô hình hóa quan hệ theo từng paper/result và học calibration
  trên một validation mới độc lập; không xem lại final-test hiện tại.

### Mới nhất: đánh giá hình thức Ontology bằng reasoner và competency questions

- [x] Tích hợp OWL-RL reasoner (`owlrl`) và tạo công cụ đánh giá có thể chạy lại bằng
  `python scripts/evaluate_ontology.py`.
- [x] Kiểm tra consistency: 575 triple ban đầu, 1.670 triple sau suy luận,
  1.095 triple suy ra và không phát hiện mâu thuẫn theo các kiểm tra OWL-RL hỗ trợ.
- [x] Hoàn thiện đủ 10 truy vấn SPARQL cho 10 competency questions; toàn bộ 10/10
  đạt số dòng kết quả tối thiểu trên các instance mẫu.
- [x] Xuất artifact đối chiếu tại `evaluation/ontology_quality_report.json` và
  `evaluation/ONTOLOGY_QUALITY_REPORT.md`.
- [x] Báo cáo thống kê 14 class, 25 object property, 10 datatype property,
  76 individual, 35/35 property có domain/range và 8 object property có inverse.
- [x] Rà soát 8 ánh xạ CSO 3.5: giữ 2 `skos:exactMatch` cho Information Retrieval/NLP,
  đổi Question Answering/RAG/Semantic Search sang 3 `skos:closeMatch` do khác vai trò
  mô hình cục bộ; thêm 3 `exactMatch` candidate có kiểm soát và sửa URI RAG sang
  `retrieval-augmented_generation`.
- [x] Chạy paired bootstrap 10.000 mẫu trên 78 câu development cho Hybrid so với
  Ontology re-ranking. Chênh lệch Recall@5 +0,0128 có CI 95%
  [-0,0256; 0,0641], MRR@5 +0,0053 có CI [-0,0045; 0,0162] và nDCG@5
  +0,0066 có CI [-0,0099; 0,0254]; tất cả đều chưa có ý nghĩa ở mức 0,05.
- [x] Lưu kết quả significance tại
  `evaluation/qasper_train_v3/development_significance.json` và
  `evaluation/qasper_train_v3/DEVELOPMENT_SIGNIFICANCE.md`.
- [x] Toàn bộ 125 test và Ruff đạt trên mã nguồn chính (`app`, `scripts`, `tests`).

### Protocol v4: development/validation/final-test mới

- [x] Tải lại QASPER train chính thức và xác minh SHA-256
  `9af08092ee26c4f700202c1f90d1592b662926f23f3a308a10ff0a53345e37fe`.
- [x] Loại 100 paper đã xuất hiện trong sáu split cũ và chia theo seed `20261003`:
  development 20 paper/74 câu, validation 10 paper/35 câu và final-test 15 paper/57 câu.
- [x] Ba split không trùng paper; manifest lưu SHA-256 cho từng file. Final-test được đánh dấu
  `sealed_not_evaluated` và chưa chạy retrieval.
- [x] Baseline development v4: Semantic tốt nhất với Recall@5 0,3270; Hybrid đạt 0,3027;
  Ontology re-ranking giữ nguyên Recall và chỉ tăng MRR@5 từ 0,2074 lên 0,2092.
- [x] Coverage development v4 còn thấp: 9/74 query có concept, 34/74 gold evidence có
  concept và chỉ 5/74 cặp query/evidence có quan hệ Ontology.
- [x] Paired bootstrap 10.000 mẫu trên development v4: Recall không đổi; MRR tăng 0,0018
  nhưng chỉ một câu thay đổi và chưa có ý nghĩa thống kê (`p=0,7489`).
- [x] Phân tích đủ 65 query chưa có concept trên development bằng top-5 semantic
  candidates: 3 câu gần ngưỡng 0,65; 27 câu có weak match và 35 câu thuộc nhóm
  vocabulary gap/câu hỏi chung. Kết quả cho thấy không nên hạ ngưỡng đồng loạt.
- [x] Loại `SampleRAGModel` (instance minh họa) khỏi vocabulary có thể link; chạy lại
  development baseline cho kết quả không đổi, xác nhận lỗi này chưa làm sai các chỉ số đã báo.
- [x] Xuất hàng đợi review tại
  `evaluation/qasper_protocol_v4/development_concept_review.csv` cùng báo cáo JSON/Markdown.
- [x] Thêm thí nghiệm query type-intent cho `Model`, `Dataset`, `Metric`, `Method`, `Task`
  dưới cờ mặc định tắt. Coverage query tăng 9/74 -> 42/74 và số cặp query/evidence
  có quan hệ tăng 5/74 -> 18/74.
- [x] Type-intent re-ranking giữ Recall@5 0,3027 và tăng MRR@5 0,2074 -> 0,2110,
  nhưng chỉ cải thiện 2/74 câu và chưa có ý nghĩa (`p=0,2704`). Query expansion giảm
  Recall@5 còn 0,2757, nên chưa bật cấu hình này làm mặc định.
- [x] Bổ sung candidate generation từ nguồn vocabulary ngoài cho 32 query còn thiếu;
  sau khi ổn định mới dùng validation để chọn cấu hình.
- [x] Tải CSO 3.5 chính thức (SHA-256 `f8dda279...f61d6b`), đọc 138.419 triple/
  14.636 topic và lấy 1.901 topic thuộc sáu nhánh AI/NLP/IR/QA/Semantic Search/ML.
- [x] Sinh top-5 CSO candidates cho 32 query còn thiếu: 15 câu có top score >= 0,60,
  nhưng bộ lọc semantic + lexical bảo thủ chỉ giữ 3 candidate để tránh false positive.
- [x] Thêm mapping `HumanEvaluation`, `TargetLanguage`, `MachineTranslation`; khi kích hoạt,
  coverage tăng 42/74 -> 45/74 và concept link 370 -> 406 nhưng MRR@5 giảm
  0,2110 -> 0,2088. Vì vậy giữ mapping trong Ontology nhưng đặt `retrievalEnabled=false`.
- [x] Chạy validation 35 câu cho type-intent bật/tắt và weight 0,0–0,20. Mọi cấu hình
  re-ranking tốt nhất đều hòa Hybrid tại weight 0,0; expansion không cải thiện.
  Khóa lựa chọn validation là Hybrid thuần và tiếp tục niêm phong final-test.
- [x] Đã triển khai Context-aware Ontology scoring v1; validation chưa cải thiện nên chưa
  bật re-ranking và chưa chạy final-test.

### Trước đó: phân tích lỗi và thử mở rộng evidence cho LLM

- Phân loại 52 case development cho thấy nút thắt chính vẫn là retrieval/context:
  22 retrieval miss, 6 câu có gold evidence ở hạng 4-5 nhưng LLM chỉ nhận top 3,
  3 gate false rejection, 10 lỗi nội dung/định dạng và 1 lỗi chọn citation.
- Thử cross-encoder trên đủ 50 câu answerable: Recall@5 tăng 0,560 -> 0,660,
  MRR tăng 0,342 -> 0,515; candidate Recall@20 là 0,860. Đây vẫn là kết quả
  development và chưa đủ để đổi retrieval mặc định.
- Agent nay cho phép cấu hình số chunk gửi sang bộ sinh từ 1 đến 5; mặc định
  vẫn là 3. Citation validator chỉ chấp nhận ID thuộc đúng số chunk được gửi.
- Trên 6 lỗi context-cutoff đã biết, 5 chunk tăng Answer-F1 0,302 -> 0,600 và
  Evidence-F1 0,000 -> 0,639. Đây là tập lỗi được chọn trước nên không dùng làm
  kết quả tổng quát.
- Đối chứng đủ cùng 50 câu answerable: 5 chunk tăng Answer-F1 0,314 -> 0,366,
  Evidence-F1 0,307 -> 0,373, citation precision/recall 0,317/0,290 ->
  0,370/0,387; số câu được trả lời giữ nguyên 40/50, không có generation error.
- Đổi lại, strict unanswerable bị từ chối đúng giảm từ 2/2 xuống 1/2 và thời
  gian trung bình tăng 10,077 -> 14,015 giây/câu. Vì an toàn quan trọng hơn,
  chưa đổi mặc định sang 5 chunk; đây chỉ là tùy chọn thí nghiệm.
- Báo cáo: `QASPER_ANSWER_EVALUATION.md`; artifacts cục bộ:
  `results/qasper_answer_error_analysis_50.json`,
  `results/qasper_cross_encoder_reranker_50.json` và
  `results/qasper_answer_evaluation_20260929T032301Z.json`.
- 103 test passed; Ruff passed; còn một cảnh báo deprecation Starlette/httpx.
- Bước kế tiếp: thêm bước kiểm tra claim có thực sự được evidence hỗ trợ hoặc
  context thích ứng, rồi đánh giá với nhiều câu unanswerable hơn; chưa chạy
  held-out cuối.

### Prototype kiểm tra answer có được citation hỗ trợ

- Đã thêm `OllamaAnswerSupportVerifier`: sau khi server xác minh sentence ID và
  quote, một lượt LLM local riêng kiểm tra answer có trả lời đúng câu hỏi và có
  được các quote hỗ trợ trực tiếp hay chỉ cùng chủ đề.
- Verifier đã chặn đúng ca unanswerable mà chế độ 5 chunk từng trả lời nhầm:
  nguồn nói về vấn đề đánh giá word embedding, không phải nhược điểm của word
  embedding được đề xuất.
- Pilot cuối trên 4 ca answerable đã biết: giữ 2 answer có nguồn trực tiếp; chặn
  1 answer thêm chữ `F1 score` khi citation chỉ ghi `micro-averaged`; chặn 1
  danh sách collection không thực sự là NLP task. Đây là hành vi an toàn hợp lý,
  nhưng chưa phải điểm benchmark vì mẫu được chọn từ lỗi đã biết.
- Đã sửa công cụ evaluation để chạy ổn khi chọn riêng toàn câu answerable hoặc
  toàn câu unanswerable; trước đó phép tính trung bình nhóm rỗng bị lỗi.
- Có thể bật bằng `ANSWER_SUPPORT_CHECK=ollama` trong API hoặc
  `--verify-answer-support` trong evaluation. Mặc định vẫn tắt vì cần thêm một
  lượt gọi Qwen3:4b, độ trễ cao và chưa đánh giá đủ false rejection.
- 107 test passed; Ruff passed; còn một cảnh báo deprecation Starlette/httpx.
- Bước kế tiếp: tạo tập nhãn supported/unsupported lớn hơn để đo precision,
  recall và chọn ngưỡng/chính sách trước khi cân nhắc bật verifier mặc định.

### Mới nhất: mở rộng đánh giá Agent lên 50 câu answerable QASPER thật

- Đã chạy toàn luồng document-scoped Hybrid + Ontology re-ranking -> evidence
  gate -> Qwen3:4b -> citation trên 50 câu answerable từ 20 paper development.
- Có thêm 2 câu strict natural unanswerable (toàn bộ annotator đều ghi
  Unanswerable); trong 20 paper đã chọn không có đủ 5 câu loại này.
- Trên 50 câu answerable: Answer-F1 0,314; Evidence-F1 0,307; citation
  precision/recall 0,317/0,290; Agent trả lời 40/50 câu.
- Agent từ chối đúng 2/2 câu unanswerable; không có generation error; thời gian
  trung bình toàn bộ 52 case là 10,077 giây/câu.
- Đã thêm retry tối đa 2 lần cho output Ollama lỗi tạm thời. Output hợp lệ
  `insufficient_evidence` không bị retry hoặc biến thành câu trả lời giả.
- Semantic diagnostic trên 50 câu: similarity trung bình 0,517, tương quan với
  token F1 là 0,839; xuất 26 ca cần review thủ công.
- Đã tiền kiểm 26 ca bằng nhãn đề xuất tách riêng: 10 đúng, 8 đúng một phần,
  8 sai; 22/26 citation hỗ trợ claim được sinh. Đây là gợi ý do AI tạo, không
  được báo cáo như human evaluation trước khi người thực xác nhận.
- Phiếu CSV giữ nguyên các cột `manual_*` trống để người chấm xác nhận hoặc sửa;
  nguồn gợi ý có giải thích được lưu tại
  `evaluation/qasper_answer_review_suggestions.json`.
- Điểm thấp hơn mẫu 20 câu là do mẫu mở rộng khó và đa dạng hơn, không phải lỗi
  chạy. Kết quả vẫn là development; chưa tải hoặc chạy held-out cuối.
- Artifacts cục bộ: `results/qasper_answer_evaluation_20260928T085754Z.json`,
  `results/qasper_answer_semantic_review_50.json` và
  `results/qasper_answer_manual_review_50.csv`.
- 99 test passed; Ruff passed; còn một cảnh báo deprecation Starlette/httpx.
- Bước kế tiếp: người dùng xác nhận/sửa nhãn 26 ca, khóa cấu hình, rồi mới chạy
  held-out đúng một lần để tránh tuning theo test.

### Mới nhất: semantic diagnostic và phiếu review thủ công

- Đã thêm `scripts/evaluate_answer_semantics.py` để tính semantic similarity
  giữa prediction và gold answer, đồng thời xuất CSV cho người đánh giá.
- Trên 20 câu answerable development: mean Answer-F1 0,433; mean semantic
  similarity 0,596; tương quan Pearson 0,839.
- Công cụ đánh dấu 10/20 câu cần review, trong đó 2 câu có F1 < 0,50 nhưng
  semantic similarity >= 0,70; đây là các ca token overlap có thể đánh giá thấp
  câu diễn đạt đúng ý.
- CSV tách riêng manual answer correctness (0/1/2), citation support (0/1) và
  ghi chú; semantic similarity chỉ là proxy, không được gọi là factual accuracy.
- Rà soát ban đầu xác nhận citation đúng với claim chưa đảm bảo claim trả lời
  đúng trọng tâm; trường hợp PAN 2017 là ví dụ rõ.
- Báo cáo: `ANSWER_SEMANTIC_REVIEW.md`; artifacts cục bộ trong `results/`.
- 97 test passed; Ruff passed; còn một cảnh báo deprecation Starlette/httpx.
- Bước kế tiếp: người đánh giá điền nhãn thủ công trên mẫu lớn hơn, sau đó báo
  cáo answer correctness và citation support tách biệt với token/evidence F1.

### Mới nhất: định dạng câu trả lời theo loại câu hỏi

- Đã thêm phân loại tất định từ chính câu hỏi: `boolean`, `number`,
  `short_phrase_or_list`, `explanation`; không dùng nhãn gold hoặc nội dung
  held-out.
- Chỉ câu boolean được phép bắt đầu Yes/No; câu số trả giá trị + đơn vị trước;
  câu what/which/who trả cụm ngắn hoặc danh sách; câu how dùng một câu giải thích.
- Đối chứng đủ 22 câu development với retrieval/gate mặc định không đổi:
  Answer-F1 answerable tăng 0,349 -> 0,433; số câu trả lời tăng 16 -> 17;
  vẫn từ chối đúng 2/2 unanswerable và không có generation error.
- Citation precision/recall giữ nguyên 0,400/0,375; Evidence-F1 giảm nhẹ
  0,425 -> 0,417; thời gian tăng 9,738 -> 10,508 giây/câu.
- Kết luận: giữ thay đổi vì tăng chất lượng answer rõ và không giảm an toàn hay
  citation; định dạng không thay thế việc cải thiện evidence selection.
- Báo cáo: `QASPER_ANSWER_EVALUATION.md`; log cục bộ:
  `results/qasper_answer_evaluation_20260928T082453Z.json`.
- 95 test passed; Ruff passed; còn một cảnh báo deprecation Starlette/httpx.
- Bước kế tiếp: tách các câu evidence đúng nhưng Answer-F1 còn thấp để đánh giá
  lỗi nội dung và độ đầy đủ; không tiếp tục sửa prompt theo từng câu riêng lẻ.

### Mới nhất: hiệu chỉnh evidence gate cho cross-encoder

- Đã mở rộng Evidence Gate để hiểu điểm của phương pháp cross-encoder nhưng
  không thay đổi gate hoặc retrieval mặc định của Agent.
- Quét 20 cấu hình trên nửa development và xác minh trên nửa paper còn lại,
  kèm negative ghép sai-paper; không dùng held-out.
- Chọn ngưỡng cross-encoder 0,50 và lexical overlap 3. Trên verification,
  balanced accuracy tăng rất nhẹ 0,7130 -> 0,7135, precision 0,514 -> 0,529,
  specificity 0,600 -> 0,644; recall giảm 0,826 -> 0,783.
- Kiểm tra mục tiêu 3 câu bị từ chối và 2 câu unanswerable: sửa được 1 câu với
  Answer-F1 0,902; 1 câu vẫn bị từ chối; 1 câu qua gate và dẫn đúng evidence
  nhưng Answer-F1 0,0; vẫn từ chối đúng 2/2 câu unanswerable.
- Kết luận: gate chỉ giải quyết một phần; không nên tiếp tục hạ ngưỡng. Lỗi còn
  lại nằm ở ranking/context và answer generation.
- Báo cáo: `EVIDENCE_GATE_CALIBRATION.md`; log cục bộ:
  `results/cross_encoder_gate_calibration.json`.
- 90 test passed; Ruff passed; còn một cảnh báo deprecation Starlette/httpx.
- Bước kế tiếp: cải thiện lựa chọn/diễn đạt câu trả lời từ evidence đã đúng,
  không tuning thêm gate trên cùng tập development.

### Mới nhất: thí nghiệm cross-encoder reranker trên QASPER development

- Chẩn đoán 8 retrieval miss cho thấy 7 câu vẫn có gold evidence trong top 20;
  vấn đề chính là xếp hạng chứ không phải mất chunk hay lỗi đọc dữ liệu.
- Đã thêm thí nghiệm rerank 20 ứng viên Hybrid + Ontology bằng
  `cross-encoder/ms-marco-MiniLM-L6-v2`, giữ nguyên các baseline cũ.
- Trên cùng 20 câu answerable development, Recall@5 tăng từ 0,600 (12/20)
  lên 0,850 (17/20), MRR tăng từ 0,424 lên 0,566; candidate recall@20 là 0,950.
- Reranker chạy CPU vì PyTorch trong `.venv` là bản CPU-only; Ollama vẫn dùng
  GPU độc lập. Chưa cần cài lại PyTorch CUDA cho model nhỏ này.
- Không mở hoặc chạy held-out. Đây là kết quả chọn hướng trên development,
  chưa phải kết quả cuối.
- Đã tích hợp thành phương pháp riêng `hybrid_ontology_cross_encoder`, giữ
  phương pháp cũ và mặc định Agent để phục vụ ablation.
- Đối chứng end-to-end cùng prompt mới: cross-encoder tăng Evidence-F1 từ
  0,425 lên 0,450 và citation P/R từ 0,400/0,375 lên 0,425/0,425, nhưng
  Answer-F1 giảm từ 0,349 xuống 0,292, số câu trả lời giảm 16 xuống 15 và
  thời gian tăng từ 9,738 lên 12,642 giây/câu.
- Vì retrieval tốt hơn chưa chuyển thành answer tốt hơn, Agent vẫn dùng
  `hybrid_ontology_rerank` mặc định; cross-encoder chỉ là tùy chọn thí nghiệm.
- Báo cáo: `CROSS_ENCODER_RERANKER.md`; log cục bộ:
  `results/qasper_cross_encoder_reranker.json`.
- 89 test passed; Ruff passed; còn một cảnh báo deprecation Starlette/httpx.
- Bước kế tiếp: phân tích sự lệch giữa retrieval metric và answer metric,
  đặc biệt evidence gate và lựa chọn top 3 đưa vào LLM; chưa đổi mặc định.

### Mới nhất: phân tích lỗi và cải thiện câu trả lời trực tiếp

- Đã thêm công cụ phân tích 22 case baseline thành các nhóm: 8 retrieval miss,
  7 lỗi nội dung/định dạng câu trả lời, 2 lỗi do chỉ đưa top 3 vào LLM, 1 lần
  evidence gate từ chối sai, 2 câu thành công và 2 lần từ chối đúng câu
  unanswerable.
- Đã bổ sung chế độ chọn `question_id` để chỉ chạy lại case development cần
  kiểm tra, không mở hoặc dùng held-out.
- Prompt Qwen3:4b nay yêu cầu trả lời trực tiếp trước: câu boolean bắt đầu bằng
  `Yes`/`No`; câu hỏi số, tên, task, metric hoặc danh sách nêu giá trị trước.
- Chạy lại đúng 7 case lỗi định dạng: Answer-F1 tăng từ 0,201 lên 0,563;
  Evidence-F1 tăng từ 0,690 lên 0,881; citation precision/recall đạt
  0,929/0,857; không có generation error, 2 câu đạt Answer-F1 1,0.
- Đây là phép so sánh development có chủ đích trên lỗi đã biết, không thay thế
  baseline 22 câu và không phải kết quả held-out. Nút thắt tiếp theo là 8
  retrieval miss, không còn chủ yếu là cách diễn đạt của LLM.
- Báo cáo: `QASPER_ANSWER_EVALUATION.md`; log chi tiết cục bộ:
  `results/qasper_answer_evaluation_20260927T120906Z.json`.
- 81 test passed; Ruff passed; còn một cảnh báo deprecation Starlette/httpx.
- Bước kế tiếp: sửa retrieval miss trên development bằng chẩn đoán theo từng
  phương pháp, không chỉnh theo held-out; sau đó chạy lại baseline lớn hơn.

### Mới nhất: baseline Answer-F1/Citation trên QASPER thật

- Đã tải lại QASPER train/dev v0.3 chính thức và xác minh SHA-256 khớp
  `a28fdf...b5a`; đủ 20/20 paper development hiện tại, không dùng held-out.
- Đã thêm bộ đọc reference answer theo evaluator chính thức: extractive,
  abstractive, boolean và unanswerable; tính Answer-F1 token và Evidence-F1.
- Đã thêm `scripts/evaluate_qasper_answers.py`, chạy toàn luồng document-scoped
  retrieval -> Ontology re-ranking -> evidence gate -> Qwen3:4b -> citation.
- Mẫu gồm 20 câu answerable từ 20 paper khác nhau. Trong chính 20 paper này chỉ
  có 2 câu mà mọi annotation đều là unanswerable, nên thực tế chạy 22 thay vì
  25 câu; Agent từ chối đúng 2/2 câu unanswerable tự nhiên.
- Trên 20 câu answerable: Answer-F1 0,246; Evidence-F1 0,358; citation precision
  0,300; citation recall 0,375; Agent trả lời 15 và từ chối 5.
- Toàn bộ 22 câu: Answer-F1 0,315; Evidence-F1 0,417; không có generation error;
  trung bình 13,081 giây/câu, cold case đầu 67,313 giây.
- Đây là baseline development, không phải điểm luận văn/held-out. Boolean answer
  còn dài dòng thay vì trả lời trực tiếp Yes/No; retrieval/citation vẫn là nút thắt.
- Báo cáo: `QASPER_ANSWER_EVALUATION.md`; log chi tiết cục bộ:
  `results/qasper_answer_evaluation_20260927T115655Z.json`.
- 79 test passed; Ruff passed; còn một cảnh báo deprecation Starlette/httpx.
- Bước kế tiếp: error analysis theo bốn nhóm retrieval miss, gate rejection,
  answer error, citation error; sau đó sửa direct-answer format trên development.

### Mới nhất: hiệu chỉnh Evidence Gate trên QASPER development

- Đã thêm cấu hình ngưỡng cho `EvidenceGate` và công cụ
  `scripts/calibrate_evidence_gate.py`; công cụ từ chối chạy trên held-out.
- Chia 20 paper development thành 10 paper chọn ngưỡng và 10 paper xác minh
  nội bộ. Một case được xem là có evidence khi gold QASPER nằm trong top 3 mà
  LLM nhận; ghép câu hỏi với paper kế tiếp để tạo case thiếu bằng chứng tổng hợp.
- Đã so 576 cấu hình. Trên 68 case xác minh, balanced accuracy tăng từ 0,549
  lên 0,657; specificity tăng từ 0,275 lên 0,490; recall giữ nguyên 0,824;
  false positive giảm từ 37 xuống 26 và false negative giữ nguyên 3.
- Ngưỡng được khóa: Ontology 0,80; Semantic 0,55 với overlap 2; nhánh kết hợp
  BM25 + Semantic dùng Semantic 0,40 với overlap 3.
- Đây là proxy development có negative sai-paper tổng hợp; precision mới 0,350,
  chưa đủ coi answerability đã giải quyết. Chưa dùng hoặc chạy lại held-out.
- Báo cáo: `EVIDENCE_GATE_CALIBRATION.md`; log chi tiết cục bộ:
  `results/evidence_gate_calibration.json`.
- 77 test passed; Ruff passed; còn một cảnh báo deprecation Starlette/httpx.
- Bước kế tiếp: đánh giá thủ công answer/citation trên mẫu QASPER lớn hơn và
  bổ sung câu unanswerable tự nhiên trước khi cân nhắc chạy held-out cuối cùng.

### Mới nhất: smoke Agent end-to-end trên QASPER development

- Đã thêm `scripts/smoke_qasper_agent.py` để chạy văn bản QASPER thật qua
  retrieval -> Ontology -> evidence gate -> Qwen3:4b -> citation. Script chặn
  tập held-out và có chế độ retrieval-only để chẩn đoán sáu cấu hình.
- Lần đầu tìm chung 20 paper chỉ có 1/5 câu thấy gold evidence trong top 5;
  Agent vẫn trả lời 4/5 nhưng chỉ 1 câu dẫn gold. Kết quả này phát hiện nguy cơ
  lấy bằng chứng đúng chủ đề nhưng sai paper.
- Đã bổ sung `document_id` tùy chọn cho `/search`, `/ask`, BM25, Semantic,
  Hybrid và Agent. Câu QASPER nay được tìm trong đúng paper của nó; đây là
  ngữ cảnh vốn có của QASPER và cũng cần thiết khi ứng dụng chứa nhiều PDF.
- Chẩn đoán cùng 5 câu cho thấy BM25 hit 3/5, Semantic 2/5, Hybrid 2/5,
  Hybrid + re-ranking 2/5, trong khi hai nhánh có expansion chỉ hit 1/5 ở top 5.
  Query expansion làm câu OpenIE từ hạng 1 rơi khỏi top 5.
- Phát hiện Agent chưa dùng cấu hình đã khóa trong tài liệu: Agent còn gọi cả
  expansion + re-ranking dù development đã chọn re-ranking-only. Đã đồng bộ
  Agent sang `hybrid_ontology_rerank`, không đổi trọng số và không dùng held-out.
- Lần xác nhận cuối trên đúng 5 câu: retrieval hit 2/5; Agent trả lời 3 và từ
  chối 2; 2/3 câu trả lời dẫn đúng gold evidence. Câu còn lại dùng đoạn cùng
  paper nhưng ngoài gold, cho thấy evidence gate còn dễ chấp nhận concept mạnh.
- Log cuối: `results/qasper_agent_smoke_20260926T170515Z.json`. Đây là smoke
  development rất nhỏ, không phải kết quả luận văn hoặc đánh giá answer correctness.
- Toàn bộ 75 test passed; Ruff passed. Còn một cảnh báo deprecation từ
  Starlette/httpx. Bước tiếp theo: hiệu chỉnh evidence gate trên validation và
  mở rộng đánh giá answer/citation trên mẫu QASPER lớn hơn; chưa chạy lại held-out.

### Mới nhất: smoke tiếng Việt và xác nhận GPU

- Qwen3:4b trả lời đúng 3/3 câu có đáp án theo kiểm tra của assistant;
  từ chối 1/1 câu thiếu bằng chứng. Câu so sánh BM25/Semantic dẫn đúng hai nguồn.
- Log: results/local_llm_vi_20260926T162132Z.json. Trung bình 15,650 giây/câu,
  chạy CPU. Đây chỉ là 4 câu dữ liệu tổng hợp, đưa evidence trực tiếp vào LLM;
  chưa phải kiểm thử retrieval/evidence gate end-to-end hay đánh giá QASPER.
- Đã sửa lỗi xuất tiếng Việt trên terminal Windows cp1252 trong script thử.
- Đã cập nhật driver notebook NVIDIA cho GTX 1650 4GB từ 457.34 lên 617.14;
  bộ cài kết thúc thành công và không tự khởi động lại Windows.
- Sau khi khởi động lại Windows, Ollama nhận CUDA 13.4 và GTX 1650 (compute 7.5).
  Vulkan discovery bị watchdog timeout nhưng CUDA hoạt động. Qwen3:4b offload
  26/37 lớp, Ollama báo 67% GPU / 33% CPU và dùng khoảng 2,3 GB VRAM.
- Cold start đầu tiên mất 82,964 giây do GPU discovery, nạp model và tạo cache;
  lượt ngắn tiếp theo khi model đã nóng mất 0,692 giây, đạt 22,51 token/giây.
- Chạy lại 4 câu tiếng Việt trên GPU: 3/3 câu có đáp án đúng nguồn và 1/1 câu
  thiếu bằng chứng được từ chối; thời gian 5,797 / 6,548 / 6,671 / 2,428 giây,
  trung bình 5,361 giây/câu. Log: results/local_llm_vi_20260926T164438Z.json.
- So với đúng smoke CPU trước đó (15,650 giây/câu), lần GPU này nhanh khoảng
  2,92 lần sau khi warm. Đây không phải benchmark tổng quát hay đánh giá QASPER.
- Không thay đổi cấu hình retrieval đã khóa.


### Trạng thái mới nhất: citation bằng ID câu nguồn

- Đã đổi output LLM từ quote tự viết sang sentence_id do server cấp trong
  từng request. Server tự lấy nguyên văn câu và metadata; ID không hợp lệ trả
  lỗi generation (503), không còn giả thành model từ chối vì thiếu evidence.
- Chạy lại 10 câu fixed-evidence: trả lời 7/7 câu có đáp án; từ chối 3/3 câu
  không có đáp án. Hai câu đếm đã trả đúng 20/75. Câu paper còn thừa ý về số câu hỏi.
- Thời gian trung bình 9,862 giây/câu (5,910–13,665 giây), CPU. Không kết luận
  tăng tốc chung từ một lần chạy vì có ảnh hưởng cache và độ dài output.
- 73 test passed; Ruff passed; còn 1 cảnh báo deprecation httpx/Starlette.
- Log mới results/local_llm_sentence_ids_20260926T161317Z.json; giữ nguyên log cũ.
- Đây là kết quả smoke development do assistant kiểm tra, không phải chấm độc
  lập hay benchmark QASPER. ID đúng không chứng minh claim đúng về ngữ nghĩa.
- Chưa bật Ollama mặc định ở API; chọn ANSWER_BACKEND=ollama khi demo.
- Bước kế: câu tiếng Việt, nhiều nguồn, nội dung gây nhiễu và đánh giá end-to-end.
- Các mục bên dưới giữ lịch sử để phân biệt kết quả trước và sau sửa citation.

### Cập nhật 26/09: kiểm tra nguồn của câu trả lời

### Prototype LLM local (26/09)

- Đã thêm OllamaAnswerGenerator, bật bằng ANSWER_BACKEND=ollama; mặc định
  vẫn extractive. Model thử nghiệm dự kiến qwen3:4b, localhost:11434.
- Model trả JSON gồm các claim và quote/chunk_id. Server kiểm tra ID, quote
  nguyên văn và tự lấy metadata nguồn. Đây CHƯA phải kiểm tra entailment.
- Lỗi dịch vụ/JSON/timeout trả 503; từ chối vì evidence trả insufficient_evidence.
- 70 test passed, Ruff passed (1 cảnh báo httpx/Starlette); test LLM dùng mock,
  KHÔNG coi đây là 70 câu hỏi được model thật trả lời đúng.
- Đã có scripts/smoke_local_llm.py: 10 câu synthetic với fixed evidence,
  bao gồm 3 câu unanswerable; chỉ smoke generation, không phải benchmark QASPER.
- Lần chạy trước khi cài runtime thất bại kết nối; sau cài đã chạy đủ 10 câu thật.
- Đã cài Ollama 0.34.4 và tải qwen3:4b (digest đầu 359d7dd4bcda,
  khoảng 2,5 GB). Không cập nhật driver NVIDIA.
- Đã chạy smoke test model thật. Ollama ps xác nhận 100% CPU, context 4096,
  kích thước bộ nhớ model do Ollama báo khoảng 3,2 GB (không phải peak RAM máy).
- Hướng dẫn bật/tắt, chạy thử và giới hạn: LOCAL_LLM.md.
- Kết quả: trả lời 5/7 câu có đáp án, từ chối cả 3 câu không có đáp án.
  Hai câu đếm paper/question bị từ chối dù có evidence; chưa phân biệt model
  từ chối hay quote validator loại vì chưa lưu raw output/rejection reason.
- Thời gian trung bình 14,021 giây/câu, khoảng 3,778–30,708 giây. Assistant
  đọc 5 câu đã trả thấy có nguồn hỗ trợ, nhưng 2 câu thừa ý. Chưa chấm độc lập.
- Báo cáo lần chạy đầu: LOCAL_LLM_SMOKE_REPORT.md. Đây không phải kết quả
  QASPER hoặc đánh giá end-to-end; chưa đo answer/citation precision-recall chính thức.
- Bước kế: bổ sung logging lý do từ chối, kiểm tra 2 câu đếm, rồi thêm câu tiếng
  Việt/nhiều nguồn trước khi chạy end-to-end trên tài liệu thực.

### Chẩn đoán hai câu đếm (26/09)

- Đã chạy scripts/diagnose_local_llm.py, giữ nguyên prompt và validator.
- Model trả đúng 20 paper và 75 question, nhưng cả hai lần tự thêm `2: ` vào
  quote. Bộ kiểm tra nguồn từ chối vì không khớp nguyên văn (quote_not_verbatim).
- Lần chạy lại này không phải model chủ động từ chối. Không có raw output
  lần đầu để khẳng định chính xác chuỗi quote của lần đầu.
- Đã lưu request/response riêng trong results/local_llm_diagnostic_20260926T160840Z.json.
  Script chẩn đoán qua Ruff; không đổi logic ứng dụng hoặc benchmark.
- Hướng sửa đề xuất: model chọn ID câu nguồn, server tự lấy quote nguyên văn;
  vẫn cần kiểm tra nguồn có hỗ trợ claim hay không, không nới lỏng validator.

### Kiểm tra nguồn trích xuất (đã thực hiện trước prototype)

- Agent trích xuất chỉ trả citation của chunk thực sự chứa câu trả lời, thay vì
  tự gắn ba kết quả retrieval đầu tiên. Quote giữ nguyên câu trả lời, không cắt
  phần đầu chunk khiến mất đoạn bằng chứng.
- Câu trả lời rỗng hoặc không khớp nguyên văn evidence bị từ chối.
- Đây là kiểm tra nguồn cho chế độ trích xuất, KHÔNG chứng minh câu trả lời đúng
  về ngữ nghĩa, và chưa phải validator cho câu trả lời diễn đạt lại bằng LLM.
- Chưa gọi LLM thật, chưa chọn provider/model hoặc cấu hình chi phí API.
- Kiểm tra ngày 26/09: 62 test passed, Ruff passed. Còn 1 cảnh báo deprecation
  httpx/Starlette. Lần đầu có 2 lỗi quyền thư mục Temp; chạy lại với basetemp
  riêng trong dự án đã qua toàn bộ test. Không chạy lại benchmark held-out.
- Giữ nguyên benchmark và các held-out đã chạy. Các mốc bên dưới là lịch sử;
  ghi chú “chưa chạy held-out” ở mốc cũ không mô tả trạng thái hiện tại.

## 1. Tên đề tài

Xây dựng hệ thống AI Agent hỗ trợ hỏi đáp tài liệu PDF dựa trên RAG tăng cường Ontology.

## 2. Mục tiêu tổng thể

Hệ thống tiếp nhận tài liệu PDF, tìm các đoạn văn có liên quan, dùng Ontology để mở rộng
truy vấn và xếp hạng lại kết quả, sau đó dùng LLM tạo câu trả lời kèm tên tài liệu, số
trang và đoạn bằng chứng. Nếu tài liệu không có đủ bằng chứng, hệ thống phải từ chối suy
đoán.

## 3. Tiến độ hiện tại

### Đã hoàn thành

- [x] Tạo project Python, virtual environment và Git repository.
- [x] Cấu hình FastAPI và Swagger.
- [x] Đọc nội dung PDF theo từng trang bằng PyMuPDF.
- [x] Chia văn bản thành các chunk có overlap.
- [x] Lưu metadata cơ bản: document_id, chunk_id, filename và page.
- [x] Tìm kiếm từ khóa bằng BM25.
- [x] Tìm kiếm ngữ nghĩa bằng Sentence Transformers.
- [x] Hybrid Search kết hợp BM25 và Semantic bằng RRF.
- [x] Chuẩn hóa tiếng Việt có dấu/không dấu cho BM25.
- [x] API tải PDF: POST /documents.
- [x] API tìm kiếm: GET /search.
- [x] Tạo tài liệu PDF mẫu để kiểm thử.
- [x] Viết các unit test cho PDF, chunking, API và retrieval.
- [x] Tạo Ontology phiên bản đầu trong ontology/document_qa.ttl.
- [x] Tạo các class cơ bản: Paper, Section, Chunk, Concept, ResearchTask, Method, Model,
  Dataset, Metric, Result và Citation.
- [x] Tạo các property cơ bản: hasSection, hasChunk, mentionsConcept, usesMethod,
  usesDataset, evaluatesWithMetric, addressesTask, hasEvidence và relatedConcept.
- [x] Tạo một số instance mẫu: SamplePaper, QASPER, EvidenceF1,
  RetrievalAugmentedGeneration và SampleChunk.
- [x] Viết OntologyService bằng RDFLib để đọc và tra cứu Ontology.
- [x] API thống kê Ontology: GET /ontology/summary.
- [x] API xem quan hệ của concept: GET /ontology/concepts/{concept}.
- [x] Thống nhất tên class/property chính theo góp ý của giảng viên.
- [x] Thêm alias/synonym và quan hệ broader, narrower, relatedTo.
- [x] Tạo file Ontology định dạng RDF/XML: ontology/document_qa.owl.
- [x] Viết 10 competency questions.
- [x] Viết 5 truy vấn SPARQL minh họa.
- [x] Nhận diện concept và alias trong câu hỏi/chunk.
- [x] Mở rộng truy vấn bằng synonym và quan hệ Ontology.
- [x] Tính OntoScore và chạy thử Ontology-aware re-ranking.
- [x] Trả về giải thích concept và lý do tăng hạng trong kết quả tìm kiếm.
- [x] Tự động gán concept vào chunk khi tải PDF.
- [x] Tạo triple Chunk -> mentionsConcept -> Concept trong Knowledge Graph ở RAM.
- [x] Trả về số lượng concept_links sau khi ingest PDF.
- [x] Viết công cụ benchmark bốn phương pháp retrieval.
- [x] Tính tự động Precision@k, Recall@k, MRR và nDCG@k.
- [x] Tạo bộ dữ liệu benchmark mẫu gồm 8 chunk và 10 câu hỏi.
- [x] Xuất kết quả benchmark thành JSON và CSV.
- [x] Mở rộng PDF kiểm thử có kiểm soát lên 16 trang, gồm 8 trang đáp án và 8 trang gây nhiễu gần nghĩa.
- [x] Mở rộng benchmark lên 24 câu hỏi: trực tiếp, đồng nghĩa, gián tiếp, suy luận và Ontology.
- [x] Xuất chỉ số tại k=1, k=3, k=5 và thứ hạng chi tiết của từng câu hỏi.
- [x] Xuất bảng ontology_rank_changes.csv so sánh Hybrid với Hybrid + Ontology.
- [x] Chạy benchmark 24 câu hỏi: Hybrid + Ontology đạt Recall@1 0,583; Recall@3 0,917; Recall@5 0,958.
- [x] Ghi nhận q19 và q24 được Ontology đưa từ ngoài top 5 lên hạng 1.
- [x] Sửa nhãn thay đổi thứ hạng thành rescued, lost và missed_by_both.
- [x] Soạn file Word báo cáo tiến độ gồm kiến trúc, Ontology, SPARQL và kết quả thử nghiệm.
- [x] Kiểm tra PDF qua pipeline thật: trích xuất, chunking, gán concept và BM25.
- [x] Kiểm thử gần nhất: 46 test passed; Ruff không phát hiện lỗi.
- [x] Đồng bộ source code với GitHub.
- [x] Tạo giao diện demo OntoRAG tại trang chủ.
- [x] Tạo API POST /ask và AI Agent phiên bản đầu điều phối retrieval, evidence gate,
  answer generation và kiểm tra citation.
- [x] Thêm cơ chế từ chối trả lời khi evidence không đủ mạnh.
- [x] Kiểm thử tích hợp: câu hỏi về QA/NLP được trả lời kèm trang nguồn; câu hỏi ngoài
  phạm vi về giá vàng bị từ chối.
- [x] Mở rộng Ontology v2 với Paper-Author, Paper-Citation và Paper-Result.
- [x] Mô hình hóa Result liên kết Method/Model-Dataset-Metric-Value và evidence.
- [x] Bổ sung inverse property cùng domain/range cho các quan hệ cấu trúc chính.
- [x] Ánh xạ 5 concept cốt lõi với CSO v3.5 bằng skos:exactMatch và ghi lại nguồn.
- [x] Bổ sung semantic concept linking bằng embedding, giữ alias baseline và chế độ hybrid.
- [x] Thêm API kiểm tra concept linking và benchmark Precision/Recall/F1/Exact Match.
- [x] Thêm skos:definition cho các concept lõi và hiệu chỉnh ngưỡng semantic ban đầu 0,40.
- [x] Chạy benchmark concept-linking mẫu: alias Precision 1,00/Recall 0,50; semantic và
  hybrid Precision 0,462/Recall 1,00. Chỉ dùng để debug, chưa phải kết quả luận văn.
- [x] Tách ablation thành Hybrid, Hybrid + Expansion, Hybrid + Re-ranking và Hybrid + cả hai.
- [x] Chạy ablation trên bộ debug 24 câu: Recall@1 lần lượt 0,458; 0,542; 0,542;
  0,583. Kết quả chỉ kiểm tra pipeline, không dùng làm thực nghiệm chính thức.
- [x] Tải và xác minh QASPER v0.3 chính thức bằng SHA-256.
- [x] Tạo subset QASPER thật: 20 paper, 1.009 paragraph chunk và 75 câu hỏi có evidence;
  chia validation 10 paper/42 câu và test 10 paper/33 câu không trùng paper.
- [x] Chạy ablation trên validation thật: Hybrid và các nhánh Ontology hiện cho cùng kết
  quả; chỉ có 22 concept link/605 chunk, cho thấy vocabulary hiện chưa đủ độ phủ.

### Đang ở trạng thái nền móng

- [~] Ontology đã tồn tại và truy vấn được, nhưng hiện mới là dữ liệu mẫu.
- [x] Ontology đã tham gia mở rộng truy vấn và re-ranking của Hybrid Search.
- [~] Dữ liệu và chỉ mục đang lưu trong RAM, sẽ mất khi khởi động lại server.
- [~] AI Agent đã có prototype điều phối và evidence gate, nhưng tạm dừng mở rộng cho
  tới khi retrieval trên dữ liệu thực ổn định.

### Lịch sử thực nghiệm tiếp theo và các hạng mục còn lại

- [x] Ánh xạ bước đầu một phần Computer Science Ontology (CSO); sẽ mở rộng có chọn lọc
  khi vocabulary dữ liệu QASPER được xác định.
- [x] Mở rộng liên kết Paper-Author, Paper-Citation và Paper-Result.
- [x] Mô hình hóa Result liên kết Method/Model-Dataset-Metric-Value.
- [x] Bổ sung inverse property, domain/range và các quan hệ suy luận cần thiết.
- [~] Cơ chế gán concept cho chunk đã có; còn cần chạy trên tập PDF thật.
- [x] Gán nhãn thủ công 16 câu QASPER validation để so sánh concept linking; threshold 0,55
  cho Hybrid F1 0,9412, cao hơn Alias F1 0,7143 và Semantic F1 0,7586.
- [x] Đã có công cụ ghi thứ hạng trước/sau cho từng câu; còn cần chạy và chọn ví dụ tốt.
- [x] Tạo tập câu hỏi kiểm soát và gold evidence để đánh giá.
- [x] So sánh BM25, Semantic, Hybrid và Hybrid + Ontology.
- [x] Tính Precision@k, Recall@k, MRR và nDCG@k.
- [x] Tách ablation: Hybrid, +Expansion, +Re-ranking và +Expansion+Re-ranking.
- [x] Quét trọng số Ontology trên validation và chọn 0,10 cho re-ranking; test set chưa chạy.
- [x] Chạy một lần trên 33 câu QASPER test: Semantic tốt nhất trong các baseline hợp lệ.
- [x] Phân tích sau test phát hiện candidate-pool confound ở nhánh Ontology; đã sửa và thêm
  regression test, không tái dùng split này để lựa chọn mô hình.
- [x] Phân tích coverage: 0/33 query có concept, 3/33 gold evidence có concept và không có
  cặp query/evidence nào nhận được quan hệ Ontology.
- [x] Tạo vòng dữ liệu mới từ QASPER train: development 20 bài/72 câu và held-out
  20 bài/72 câu; không trùng paper với các split cũ.
- [x] Đo baseline coverage trên development mới: 1/72 query có concept, 20/72 gold evidence
  có concept và chỉ 1/72 cặp query/evidence có quan hệ Ontology.
- [x] Mở rộng 18 concept theo development: query coverage 20/72, gold coverage 33/72 và
  12/72 cặp query/evidence có quan hệ; held-out vẫn chưa mở.
- [x] Gán nhãn 20 câu development: Hybrid concept linking F1 0,9189 tại threshold 0,60.
- [x] Ablation development mới: Hybrid Recall@5 0,2037; re-ranking giữ Recall và tăng
  MRR@5 từ 0,1648 lên 0,1718; expansion gây query drift.
- [x] Khóa cấu hình v2: re-ranking only, trọng số 0,05, concept threshold 0,60.
- [x] Chạy held-out v2 đúng một lần: Hybrid và các biến thể Ontology bằng nhau vì chỉ
  1/72 query nhận diện được concept; không chỉnh tham số sau held-out.
- [x] Tích hợp Hybrid concept linking (alias + embedding, threshold 0,60) vào ingest,
  query expansion và ontology re-ranking; dùng chung embedding encoder và mã hóa chunk theo lô.
- [x] Chạy lại đúng tập development sau tích hợp semantic linking: Ontology re-ranking tăng
  Recall@5 từ 0,2037 lên 0,2176, MRR@5 từ 0,1648 lên 0,1764 và nDCG@5 từ 0,1576
  lên 0,1697; query expansion tiếp tục gây query drift.
- [x] Tạo protocol v3 hoàn toàn tách biệt: development 20 paper/78 câu và held-out
  20 paper/70 câu; cả 40 paper không trùng nhau và không trùng 60 paper đã dùng trước đó.
- [x] Chạy ablation development v3: Hybrid đạt Recall@5 0,2991 và MRR@5 0,2331;
  Ontology re-ranking không đổi, expansion giảm Recall@5 còn 0,2703.
- [x] Phân tích coverage development v3: 7/78 query có concept, 29/78 gold evidence có
  concept và chỉ 3/78 cặp có quan hệ Ontology; chưa mở held-out v3.
- [x] Sửa pipeline để phân biệt chunk đã index nhưng không có concept, mã hóa chunk theo lô,
  cache embedding câu hỏi và cache kết quả concept linking.
- [x] Gán nhãn 30 câu development v3 và bổ sung 21 concept có chọn lọc; Hybrid concept-linking
  F1 tăng từ 0,2703 lên 0,9153 tại threshold 0,65.
- [x] Coverage sau vocabulary v3: query 30/78, gold evidence 47/78 và cặp có quan hệ 18/78.
- [x] Re-ranking sau vocabulary tăng Recall@5 từ 0,2991 lên 0,3120, MRR@5 từ 0,2331
  lên 0,2385 và nDCG@5 từ 0,2306 lên 0,2371; expansion vẫn gây query drift.
- [x] Quét trọng số development v3 và khóa cấu hình: Hybrid linking threshold 0,65,
  re-ranking weight 0,05, không query expansion; held-out v3 chưa chạy.
- [x] Chạy held-out v3 đúng một lần sau commit khóa cấu hình: Hybrid và Ontology re-ranking
  cùng Recall@5 0,2629, MRR@5 0,1448 và nDCG@5 0,1722; không tuning sau test.
- [x] Coverage held-out v3 chỉ đạt query 6/70 và cặp có quan hệ 5/70, xác nhận vocabulary
  theo development chưa khái quát đủ sang các chủ đề paper mới.
- [x] Xây dựng tập dữ liệu thực từ 20 bài QASPER và 75 câu hỏi có gold evidence.
- [x] Chạy ablation đầu tiên trên 42 câu validation và ghi nhận vocabulary ban đầu chỉ
  tạo 22 concept-link, chưa làm thay đổi kết quả Hybrid.
- [x] Mở rộng vocabulary theo validation (không xem test), tăng độ phủ lên 171
  concept-link trên 605 chunk.
- [x] Chạy lại ablation: Ontology re-ranking tăng Recall@5 từ 0,3016 lên 0,3254 và
  MRR@5 từ 0,2381 lên 0,2560; query expansion còn gây query drift nhẹ.
- [x] Kiểm chứng độc lập v7 trên 20 paper/76 câu, không trùng 185 paper đã dùng: Result
  extraction đạt precision instance 90,91%, nhưng retrieval re-ranking không khái quát
  tốt hơn Hybrid (nDCG@5 0,2190 so với 0,2307). Đã khóa kết quả và không tuning trên v7.
- [x] Tạo development v8 cho context-aware Ontology scoring: 20 paper/987 chunk/73 câu,
  paper-disjoint với 205 paper của toàn bộ split trước; đây là tập được phép tuning tiếp theo.
- [x] Chạy baseline v8: Hybrid nDCG@5 0,2599, re-ranking 0,2580; chỉ 7/73 query có
  concept và generic type cue gây thay đổi thứ hạng thiếu căn cứ khi query không có topic.
- [x] Thêm context gate cho Ontology scoring trên development v8: re-ranking đạt
  Recall@5 0,3479, MRR@5 0,2708 và nDCG@5 0,2667, cao hơn Hybrid; không còn câu
  nào bị rơi khỏi top-5. Đã dừng tuning để chuẩn bị validation paper-disjoint mới.
- [x] Chạy validation v9 đúng một lần trên 20 paper/78 câu, tách khỏi 225 paper cũ:
  context-gated re-ranking bằng Hybrid trên mọi chỉ số và giữ nguyên 78/78 thứ hạng.
  Chỉ 1/78 query có concept, xác nhận nút thắt tiếp theo là khả năng khái quát concept
  linking/vocabulary chứ không còn là generic type bonus.
- [x] Rà soát protocol phát hiện benchmark QASPER trước đây truy hồi chung trên toàn bộ
  paper dù mỗi câu có `paper_id`. Đã sửa benchmark để giới hạn retrieval trong đúng paper,
  phù hợp bản chất document-grounded QA; giữ nguyên artifact cũ và không chạy lại v9.
- [x] Baseline document-scoped v10 trên 20 paper/74 câu: Hybrid Recall@5 0,6164,
  MRR@5 0,3818 và nDCG@5 0,4140. Ontology re-ranking giữ Recall nhưng làm một câu
  tụt hạng; coverage query vẫn 7/74 nhưng không còn phải dùng concept để suy ra paper.
- [x] Thử generic entity-type bonus nhỏ trong đúng paper: Recall@5 giảm còn 0,6029,
  3 câu xấu đi và 1 câu mất khỏi top-5. Đã loại candidate và giữ artifact kết quả âm.
- [x] Tách `retrieval_text` khỏi evidence/citation text và thử contextualized retrieval trên
  đúng development v10. Thêm title làm Hybrid Recall@5 giảm từ 0,6164 xuống 0,5390;
  thêm title + 80 từ abstract giảm còn 0,4507. Hai candidate đã bị loại vì context cấp
  paper bị lặp ở mọi chunk và làm giảm khả năng phân biệt passage.
- [x] Bổ sung graph-based concept-to-chunk candidate retrieval, document scope và RRF.
  Bản dùng quan hệ một bước giữ Recall@5 nhưng làm một câu tụt hạng; bản exact-only giữ
  nguyên gold rank 74/74 câu nhưng không cải thiện. Cơ chế được giữ ở trạng thái thử nghiệm,
  không thay baseline. Coverage query 7/74 là nút thắt trước khi graph có thể phát huy.
- [x] Tách threshold query/chunk theo bằng chứng từ nhãn độc lập: query 0,55, chunk 0,65.
  Query coverage tăng 7/74 -> 10/74; quan hệ query-gold tăng 2/74 -> 4/74. Graph exact
  tăng MRR@5 0,3818 -> 0,3851 và nDCG@5 0,4140 -> 0,4158, cải thiện một câu và không
  làm xấu câu nào. Candidate đã được chọn để chạy đúng một lần trên validation mới.
- [x] Tạo và chạy đúng một lần validation v11 paper-disjoint: 20 paper/1.157 chunk/73 câu,
  overlap 0 với 265 paper trước. Graph exact không khái quát (1 câu xấu, 0 cải thiện).
  Expansion cứu 2 câu vào top-5; Expansion + Re-ranking đạt Recall@5 0,4566, MRR@5
  0,3438 và nDCG@5 0,3520 so với Hybrid 0,4452/0,3283/0,3372. Do expansion từng
  giảm điểm development, chưa đổi pipeline mặc định và chưa mở final-test.
- [x] Đã có baseline development 22 câu đánh giá Answer-F1, Evidence-F1,
  citation precision/recall và unanswerable; chưa phải kết quả held-out cuối.
- [x] Đã tích hợp adapter và chạy end-to-end với LLM local thật trên QASPER.
- [~] AI Agent có nhánh Ollama, evidence gate và kiểm tra quote/ID; đã có đánh
  giá tự động bước đầu, còn cần đánh giá thủ công và tập thực nghiệm lớn hơn.
- [x] Thêm cơ chế từ chối khi không đủ evidence.
- [x] Tạo giao diện demo.
- [ ] Chuyển sang PostgreSQL + pgvector sau khi pipeline Ontology chạy đúng.

## 4. Pipeline mục tiêu

PDF
-> Chunk
-> Nhận diện/Gán Concept
-> Ontology/Knowledge Graph
-> Query Expansion
-> BM25 + Semantic Retrieval
-> RRF
-> Ontology-aware Re-ranking
-> LLM tạo câu trả lời
-> Citation và Explanation

## 5. Bước tiếp theo ưu tiên

Đã khóa phạm vi trong `PROJECT_FINISH_PLAN.md`. Không tiếp tục tạo dataset/linker mới.
Milestone còn lại là tổng hợp kết quả đã có thành gói báo cáo cuối:

1. Giữ nguyên held-out v3 đã chạy đúng một lần; không chạy lại hoặc tuning theo test.
2. Tổng hợp một bảng cuối cho BM25, Semantic, Hybrid, Ontology re-ranking và expansion.
3. Chọn 3–5 ví dụ định tính cho trường hợp Ontology giúp, không tác động và query drift.
4. Đồng bộ báo cáo Word với kết quả retrieval held-out và Answer Agent 52 case.
5. Chạy toàn bộ test và tạo tag/release mốc báo cáo.

Bảng kết quả chuẩn đã được gom tại `FINAL_EXPERIMENT_SUMMARY.md`; từ đây không lấy số
từ các lần chạy thử rời rạc nếu không ghi rõ chúng chỉ là diagnostic/development.

Ngoài phạm vi: dataset v23/v24, thêm linker/threshold thiếu giả thuyết mới, PostgreSQL,
pgvector, OCR, mở rộng giao diện và framework Agent phức tạp.

## 6. Nội dung cần có trong lần báo cáo tiếp theo

- [x] File Word báo cáo tiến độ.
- [x] Sơ đồ kiến trúc hệ thống hoàn chỉnh.
- [x] Sơ đồ Ontology và danh sách class/property.
- [x] 5-10 competency questions.
- [x] Instance mẫu tạo từ tài liệu.
- [x] 3-5 câu SPARQL minh họa.
- [x] Có ví dụ q19, q22 và q24 cho thấy Ontology thay đổi thứ hạng.
- [x] Bảng kết quả BM25, Semantic, Hybrid và Hybrid + Ontology tại k=1, 3, 5.
- [x] File ontology .owl và .ttl.
- [x] Source code và GitHub repository.

## 7. Đánh giá tổng quan

- Nền tảng RAG cơ bản: đã hoàn thành.
- Hybrid Search: đã hoàn thành.
- Ontology nền tảng: đã hoàn thành.
- Ontology-aware retrieval: semantic concept linking đã tham gia trực tiếp vào pipeline và
  re-ranking cải thiện development; expansion vẫn gây query drift. Held-out v2 đã được chạy
  đúng một lần trước thay đổi này và không được tái dùng để chọn mô hình.
- AI Agent và answer generation: đã chạy Qwen3:4b cục bộ end-to-end trên QASPER
  thật, có baseline Answer-F1/Evidence-F1/citation và thử nghiệm direct-answer;
  chất lượng còn phụ thuộc mạnh vào retrieval và chưa phải kết quả held-out cuối.
- Phần triển khai cốt lõi đã hoàn thành; phần còn lại là tổng hợp kết quả, đồng bộ báo cáo
  và đóng mốc. Không dùng phần trăm tiến độ vì dễ nhầm giữa số lượng tính năng và độ mạnh
  của bằng chứng thực nghiệm.
- Đã đủ cho báo cáo tiến độ và prototype theo yêu cầu. Kết quả held-out cho thấy Ontology
  chưa vượt Hybrid trên dữ liệu chưa thấy; phải báo cáo trung thực thay vì tiếp tục tuning.
- Bộ PDF 16 trang/24 câu chỉ dùng để debug pipeline, không dùng làm kết quả chính thức.

## 8. Lệnh kiểm tra nhanh

Mở Terminal tại thư mục project và chạy:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m ruff check .
python -m uvicorn app.main:app --reload
```

Mở Swagger tại: http://127.0.0.1:8000/docs

GitHub: https://github.com/TranKimQuang/ai-agent-rag

## 9. Quy tắc cập nhật file này

Mỗi khi hoàn thành một phần:

1. Đổi `[ ]` thành `[x]` cho công việc đã hoàn thành.
2. Ghi lại kết quả test mới nhất.
3. Cập nhật ngày ở đầu file.
4. Ghi rõ milestone đang làm và bước tiếp theo.
5. Commit và push file cùng source code lên GitHub.
# Mốc 20/10/2026: chuyển trọng tâm sang báo cáo đồ án

- [x] Khóa phạm vi phát triển pipeline cốt lõi; không ưu tiên giao diện, PostgreSQL,
  pgvector, OCR hoặc framework Agent mới.
- [x] Lập cấu trúc chuyển báo cáo tiến độ thành báo cáo đồ án tại
  `THESIS_REPORT_REBUILD_PLAN.md`, gồm bốn câu hỏi nghiên cứu và bản đồ thí nghiệm.
- [ ] Chuyển nội dung hiện có sang mẫu báo cáo đồ án của khoa và bổ sung Related Work.
- [ ] Chuẩn bị validation/test cuối chưa xem nếu tiếp tục thay đổi phương pháp.
- [ ] Mở rộng natural unanswerable và hoàn thành human evaluation bởi hai người thật.

# Mốc 29/10/2026: Selective Ontology-aware Retrieval

- [x] Thêm phương thức `hybrid_selective_ontology`: Ontology chỉ re-rank khi
  confidence vượt threshold; confidence thấp giữ nguyên thứ hạng Hybrid với
  `lambda = 0`.
- [x] Công khai score breakdown gồm link confidence, ambiguity margin, nguồn
  linking, specificity, relation strength và Result context.
- [x] Bổ sung intervention metrics: tỷ lệ can thiệp, rescued, improved, worsened
  và lost tại Top-k.
- [x] Viết công thức, pseudo-code và protocol khóa test trong
  `SELECTIVE_ONTOLOGY_METHOD.md`.
- [x] Tạo prototype Result-centric `result_graph` và `hybrid_result_graph`, trả
  về evidence path gồm các cạnh thật tồn tại trong Knowledge Graph.
- [x] Lập bảng thiết kế thực nghiệm cuối tại `FINAL_EXPERIMENT_DESIGN_V2.md`.
- [x] Chạy smoke test trên bộ mẫu 10 câu; đây chỉ là kiểm tra pipeline, không
  phải kết quả nghiên cứu và không sử dụng final test.
- [x] Tạo validation mới, loại 470 paper từng dùng; ba split development,
  validation và final test không trùng paper. Khóa Selective Ontology threshold
  `0.85` bằng tie-break bảo thủ trên 31 câu validation; final test chưa chạy.
- [x] Xác định trước tập câu hỏi Result-centric chỉ từ question text rồi chạy ablation
  Hybrid / Graph-only / Hybrid + Graph.
- [x] Validation Graph chạy đúng một lần với trọng số khóa `1.0`: Hybrid + Graph
  hòa Hybrid ở Recall@5 (`0.4107`) nhưng thấp hơn ở MRR@5 và nDCG@5; Graph path
  chạm gold ở 1/14 câu. Kết quả được giữ như negative result.
- [x] Giữ final test niêm phong; hash và trạng thái nằm trong
  `evaluation/qasper_selective_protocol_v1/protocol_manifest.json`.
- [x] Kiểm tra toàn bộ sau mốc final: `215 passed`, Ruff sạch; còn một cảnh báo
  deprecation Starlette/httpx đã biết và không ảnh hưởng kết quả.

# Mốc 04/11/2026: chạy final test đúng một lần

- [x] Push mốc validation `f707357` lên `origin/main` trước khi mở final test.
- [x] Khóa runner có kiểm tra SHA-256 và từ chối ghi đè tại commit `e11124f`.
- [x] Chạy final test 20 paper/1.039 chunk/28 câu đúng một lần. Hash dataset khớp
  manifest niêm phong.
- [x] Selective Ontology `tau=0.85` can thiệp 2/28 câu, cải thiện một gold rank,
  không làm xấu hoặc mất câu Top-5. Recall@5 giữ `0.4286`; MRR@5 tăng từ
  `0.3286` lên `0.3315`; nDCG@5 tăng từ `0.3303` lên `0.3318`.
- [x] Result Graph final trên 9 câu preselected: graph path có ở 3/9 nhưng không
  chạm gold evidence; Hybrid + Graph thấp hơn Hybrid. Giữ đây là prototype giải
  thích và negative result, không chọn làm retriever cuối.
- [x] Lưu kết quả và hash trong
  `evaluation/qasper_selective_protocol_v1/final_test/FINAL_TEST_SUMMARY.md`;
  không tiếp tục tuning hoặc chạy lại trên final split.

# Mốc 17/11/2026: khóa bộ human evaluation dễ chấm

- [x] Chọn trước 50 câu QASPER theo quy tắc performance-blind, gồm 35 câu có đáp án
  và 15 natural unanswerable, trải trên 50 paper chưa dùng trong các artifact đánh giá
  trước đó.
- [x] Khóa dataset, source và selection manifest tại
  `evaluation/qasper_human_evaluation_v1/`; mỗi câu có ID ổn định để hai người chấm
  đối chiếu độc lập.
- [x] Chạy Answer Agent đúng một lần trên bộ đã khóa bằng Qwen3:4b cục bộ, không lỗi
  generation. Kết quả tự động ban đầu: Answer-F1 `0.5000`, Evidence-F1 `0.3000`,
  citation precision/recall `0.3000/0.3000`, natural-unanswerable refusal rate
  `0.6667`. Đây chưa phải human evaluation cuối.
- [x] Tạo hai phiếu Google Sheets riêng cho Người chấm 1 và Người chấm 2, gồm ba tab
  `Hướng dẫn`, `Chấm nhanh`, `Bằng chứng`; có câu hỏi tiếng Việt, evidence tiếng Anh
  gốc, dropdown nhãn, màu trạng thái, bộ đếm tiến độ và cột `Không chắc` để chuyển
  sang adjudication.
- [x] Hai người hoàn thành 20 câu answerable và 10 câu natural unanswerable theo
  cùng rubric; giữ nguyên bốn phiếu gốc và phân xử bảy bất đồng riêng.
- [x] Tổng hợp agreement/Kappa: citation trùng `23/30` (`76,7%`, κ `0,662`);
  quyết định trả lời/từ chối trùng `29/30` (`96,7%`, κ `0,927`).
- [x] Sau phân xử, citation trực tiếp hoặc hỗ trợ một phần đạt `13/18` câu đã trả
  lời (`72,2%`); quyết định trả lời/từ chối được chấm Đúng ở `20/30` câu (`66,7%`).
- [x] Lưu artifact tại `evaluation/qasper_human_evaluation_v1/` và Google Sheet
  tổng hợp. Ghi rõ đây là human review có hướng dẫn nếu hai người đã trao đổi nhãn
  cụ thể, không tuyên bố annotation hoàn toàn độc lập.

# Mốc 02/12/2026: phản hồi hoàn thiện trước bảo vệ

- [x] Giữ nguyên final test đã mở; mọi phân tích mới được ghi rõ là hậu nghiệm,
  không dùng để tuning hoặc thay đổi metric đã công bố.
- [x] Phát lại đúng hai câu đã được Selective Ontology kích hoạt bằng dataset hash
  và cấu hình khóa. Top-5 tái lập khớp hoàn toàn artifact final.
- [x] Lưu concept, feature gate, score breakdown và thay đổi thứ hạng tại
  `evaluation/qasper_selective_protocol_v1/posthoc_analysis/`.
- [x] Thống kê 26 câu gate không kích hoạt: 22 câu không có query concept đủ tin
  cậy, 2 câu không có relation support và 2 câu có semantic link yếu/mơ hồ.
- [ ] Thử nghiệm LLM structured extraction + SHACL trên paper mới, có nhãn kiểm
  tra thủ công và Precision/Recall/F1; không sử dụng final split.
  - [x] Khóa pilot result-rich gồm 5 paper/15 context mới, không trùng các paper
    xuất hiện trong artifact đánh giá JSON hiện có.
  - [x] Chạy Qwen3:4b local với JSON schema; thêm exact-evidence validation,
    SHACL, RDF output và nhật ký candidate bị loại.
  - [x] Tái xác thực offline v2.1, không gọi lại LLM: 37 candidate, giữ 2, loại
    35; 15/15 graph hợp cấu trúc. Đây chưa phải accuracy.
  - [x] Tạo phiếu manual gold và script tính exact-tuple/slot-level
    Precision/Recall/F1 có kiểm tra completeness.
  - [x] Tự chấm AI-assisted đủ 15 context: 18 tuple tham chiếu tạm thời; v2.1
    đạt exact precision `1,000`, recall `0,111`, F1 `0,200`. Kết quả cho thấy
    validator quá chặt và chỉ dùng để chẩn đoán, không gọi là human gold.
  - [x] Validation v2.3 mở rộng evidence tối đa ba câu và chuẩn hóa vai trò có
    kiểm soát: giữ 5/5 tuple đúng, exact precision `1,000`, recall `0,278`, F1
    `0,435`; slot F1 `0,442`. Giữ nguyên chặn cited prior work, sample size,
    generic model và threshold giả metric.
  - [x] Rerun Qwen3:4b bằng prompt đa câu v3 không cải thiện (`2/18`, F1
    `0,200`, khoảng 783 giây); lưu như negative result, không tiếp tục prompt
    tuning trên 15 context để tránh overfit.
  - [x] Hoàn thành human review có hiển thị đề xuất AI trên đủ 15 context: 7
    đồng ý, 1 sửa, 6 không-result và 1 không chắc được loại theo quy tắc bảo thủ.
    Reference có 15 tuple; v2.3 đạt exact precision `1,000`, recall `0,333`, F1
    `0,500`; slot F1 `0,506`.
  - [ ] Hoàn thành gold thủ công độc lập cho 15 context rồi mới chạy scorer và
    đưa số liệu vào báo cáo. Phiếu hiện tại không được tính là blind independent
    gold vì người chấm đã nhìn thấy đề xuất AI.
- [x] Triển khai claim-level verification và so sánh với whole-answer verifier
  trên tập câu hỏi độc lập.
  - [x] Khóa 8 paper mới; sinh một lần rồi replay hai verifier trên cùng frozen
    claims/evidence để loại nhiễu generation.
  - [x] Trên 6 frozen answer, hai verifier đồng ý 5; claim-level chặn một unsafe
    acceptance của whole-answer nhưng chấp nhận 0/6. Giữ đây là pilot cho thấy
    trade-off an toàn–utility, chưa phải kết quả human evaluation cuối.
- [x] Đồng bộ cấu hình runtime/README với cấu hình phương pháp cuối, nhưng giữ
  nguyên artifact và kết luận final test.
- [x] Hoàn thiện giao diện Answer Agent: hiển thị câu trả lời/từ chối, confidence,
  concept, evidence gate, Selective Ontology gate cùng feature, citation, evidence
  path, trace xử lý và liên kết mở đúng trang PDF đã tải trong phiên chạy.
- [x] Mở rộng báo cáo Word và kiểm tra lại checksum gói nộp ở mốc 24/12.
- [ ] Quay video demo theo kịch bản ở mốc 24/12.

# Mốc 08/12/2026: UX hỏi đáp theo một tài liệu

- [x] Mỗi lần chỉ giữ một PDF/index hoạt động; tải PDF mới thay nguyên runtime
  retrieval + Ontology + Agent và chặn `document_id` cũ.
- [x] Dùng dấu vân tay nội dung làm `document_id` để cùng một PDF tải lại vẫn nối
  được lịch sử câu hỏi cục bộ.
- [x] Tách `Chế độ người dùng` và `Chế độ debug`; mặc định ẩn score, gate feature,
  chunk ID, phương pháp ablation và trace kỹ thuật.
- [x] Thêm lịch sử câu hỏi theo PDF và đánh giá `Đúng / Thiếu / Sai`, lưu append-only
  trong JSONL để phục vụ debug mà không sửa ngược câu trả lời cũ.
- [x] Khi gửi câu mới, xóa kết quả cũ và thay bằng trạng thái tiến trình của yêu cầu mới.
- [x] Bổ sung `POST /ask/stream` phát NDJSON event từ đúng các bước backend thật;
  không dùng timer/animation giả để suy đoán tiến độ.
- [x] Kiểm tra trực tiếp hai chế độ, drawer lịch sử và console trình duyệt; nhóm test
  UX/API/Agent đạt `34 passed`.

# Ghi chú UX còn lại

- [x] Khi người dùng gửi câu hỏi mới, xóa ngay toàn bộ câu trả lời, confidence,
  concept, gate, citation và trace của câu trước; tuyệt đối không để kết quả cũ
  nằm trên màn hình trong lúc câu mới đang chạy.
- [x] Khung kết quả phải hiện lại chính câu hỏi đang xử lý và timeline chi tiết:
  `Tiếp nhận câu hỏi` → `Truy hồi BM25/Semantic` → `Hợp nhất và re-ranking` →
  `Đánh giá Selective Ontology gate` → `Kiểm tra Evidence gate` →
  `Sinh claim trả lời` → `Xác minh claim và citation` → `Hoàn tất/Từ chối`.
- [ ] Mỗi bước cần có trạng thái riêng `chờ` / `đang chạy` / `hoàn tất` /
  `bị bỏ qua` / `thất bại`, kèm mô tả ngắn và thời gian nếu có. Khi lỗi xảy ra,
  giữ timeline ở bước lỗi thay vì khôi phục câu trả lời cũ.
- [x] Không dùng animation giả để mô phỏng tiến độ. Muốn timeline phản ánh đúng
  bước backend đang chạy thì bổ sung streaming event (ưu tiên SSE) hoặc job ID +
  polling; bản ghi JSONL chỉ được chốt sau khi yêu cầu kết thúc.
- [x] Chỉ triển khai nhóm thay đổi giao diện này sau khi hoàn tất lượt test PDF
  hiện tại và đã tổng hợp đủ lỗi, tránh sửa nhỏ lẻ theo từng câu.

# Mốc 26/12/2026: passage-seeded Ontology candidate retrieval

- [x] Tham khảo HippoRAG 2 (ICML 2025), Knowledge Guided Text Retrieval, LightRAG (EMNLP 2025) và G-Retriever (NeurIPS 2024). Chọn giả thuyết truyền điểm từ chunk Hybrid đã truy hồi qua RDF paper-scoped, có đối chứng adjacency và Hybrid mở rộng cùng ngân sách ứng viên.
- [x] Development v10, 74 câu: Hybrid 20 + Ontology PPR + cùng cross-encoder đạt Recall@5 `0.6590`, MRR@5 `0.4041`, so với Hybrid 25 + cross-encoder `0.6441`, `0.3995`. Ontology trực tiếp thêm hai gold ID ngoài Hybrid 25 ở hai câu; một được đưa vào Top-5 (corpora, paper 1911.03154, qua Metric BLEU, hạng 3).
- [x] Khóa phương pháp/hash dữ liệu và chạy một lần validation riêng 20 paper chưa dùng, 847 chunk/26 câu. Hybrid 25 và Ontology có Recall@5 cùng `0.6923`; Ontology MRR@5 `0.5699`, thấp hơn Hybrid `0.5718`. Ontology bổ sung một gold ID ngoài Hybrid 25 nhưng không vào Top-5; adjacency cũng tìm được ID đó. Kết quả chưa chứng minh lợi ích khái quát.
- [x] Lưu protocol, kết quả từng câu và đường dẫn graph tại `evaluation/passage_seeded_ontology_development_v1/` và `evaluation/passage_seeded_ontology_validation_v1/`. Giữ cấu hình runtime và các kết quả final/held-out đã khóa.
- [x] Pilot ReLiK reader-only trên 40 câu concept development v22: F1 0.0 (22 taxonomy candidates); positive control entity linking hoạt động, hai control NLP không liên kết được. Không tích hợp ReLiK; kết quả local tại workspace `evaluation/relik_concept_linking_pilot_v1/`.
- [ ] Nếu tiếp tục mở rộng, ưu tiên index quan hệ/fact được chứng minh bằng đoạn văn trong từng paper và truy hồi trực tiếp theo predicate (query-to-fact), đo candidate recall trước fusion; không tiếp tục chỉnh PPR cap/hệ số trên validation đã mở.

## Truy hồi trực tiếp query-to-fact (26/12/2026)

- [x] Tạo index từ RDF hiện tại cho toàn bộ các câu hỏi, gồm Method, Model, Dataset, Metric, Result và concept mention; mỗi record có cạnh về chunk nguồn, không suy diễn metric-value pairing.
- [x] Development 74 câu: Result-fact channel + cùng cross-encoder đạt candidate Recall `0.9624`, Recall@5 `0.6712`, MRR@5 `0.4176`; Hybrid 25 + cùng cross-encoder đạt `0.9387`, `0.6441`, `0.3995`. Tìm hai gold ngoài Hybrid 25 và đưa lên hạng 1/3; các fact khớp gián tiếp, chưa chứng minh hiểu predicate.
- [x] Validation độc lập 20 paper mới, 28 câu, 1.077 chunk: Result-fact Recall@5 `0.5502`, Hybrid 25 `0.5859`. Không có gold mới do fact channel trực tiếp truy hồi; một gold đến từ text fallback. Chỉ 321/1.077 chunk có record RDF được lập chỉ mục. Negative result, không tích hợp mặc định.
- [x] Lưu `evaluation/query_to_fact_development_v1/`, `evaluation/query_to_fact_validation_v1/`; hash protocol được khóa. Không mở final hoặc held-out để tuning.
- [ ] Nếu tiếp tục, đánh giá độ bao phủ và độ đúng fact có trích dẫn từ đoạn nguồn trên development trước khi tăng ứng viên theo graph. Tập trung vào chất lượng tri thức theo paper, vẫn duy trì Hybrid cho toàn bộ dạng câu hỏi.

## Chẩn đoán nguyên nhân Ontology (26/12/2026)

- [x] Dùng Graphify tra code index/ranker/fact; đối chiếu concept-linking v19 (recall 40%, F1 51,61%), pilot Result v2.3 (recall 33,33%, F1 50%, human-reviewed có gợi ý AI) và fact index validation (321/1.077 chunk, không có gold mới do fact channel trực tiếp tìm).
- [x] Chạy oracle development 74 câu: Hybrid 25 + cross-encoder Recall@5 `0.6441` (54/74 hit); thêm mọi gold ngoài candidate pool nhưng giữ ranker đạt `0.6847` (57/74); oracle xếp hạng trong pool hiện có đạt `0.9297` (70/74); oracle đầy đủ `0.9910` (74/74). Đây là chẩn đoán giả lập dùng gold ID, không phải kết quả phương pháp triển khai.
- [x] 16/20 câu Top-5 zero-hit đã có gold trong pool; chỉ 4 không có gold nào trong pool. Xếp hạng/chọn evidence là nút thắt lớn hơn candidate recall trên development này. Lưu `evaluation/ontology_root_cause_development_v1/`.
- [x] Dừng vòng lặp thử các biến thể Ontology retrieval/fusion theo cấu hình hiện tại. Giữ phương pháp khóa, kết quả âm và báo cáo trung thực; không sửa theo final/held-out.

## Mốc 27/12/2026: Discourse Ontology + BGE reranker

- [x] Dùng Graphify xác định điểm scoring, tạo schema thử nghiệm 10 vai trò discourse gắn với heading, paper/section/chunk và chỉ bổ sung label vào input reranker. Không thay đổi citation, text gốc hoặc runtime mặc định.
- [x] Cài BAAI/bge-reranker-base và PyTorch CUDA riêng; GTX 1650 hoạt động FP32, không thay đổi PyTorch CPU của app. Smoke BGE 25 pair: CPU 5,58s, GPU 1,10s.
- [x] So sánh 4 phương pháp trên cùng Hybrid pool 25; development 74 câu và paper-disjoint replay 28 câu (đã mở trước đó). GPU MiniLM tái lập đúng toàn bộ 102 ranking CPU cũ.
- [x] Recall@5 development: MiniLM `0.6441`, MiniLM+discourse `0.6144`, BGE `0.5525`, BGE+discourse `0.5331`. Replay: `0.5859`, `0.5085`, `0.5986`, `0.5629`. BGE riêng tăng MRR replay, giảm development; thêm discourse giảm Recall@5 ở cả hai model và hai tập. Không có bằng chứng cải thiện ổn định.
- [x] Lưu đầy đủ `evaluation/discourse_reranking_pilot_v1/`. Giữ cấu hình production và final/held-out đã khóa. Không tiếp tục tuning role prefix theo các kết quả đã xem.

## Chẩn đoán nhãn evidence QASPER (27/12/2026)

- [x] Rà soát 16 câu development có gold trong Hybrid-25 nhưng không xuất hiện Top-5. Đối chiếu answer annotation gốc và 80 đoạn truy hồi. AI-assisted review: 6 có evidence thay thế hỗ trợ trực tiếp, 1 có khả năng tương đương khi ghép đoạn, 4 hỗ trợ một phần, 1 cách hiểu khác, 1 reference chưa rõ, 2 không hỗ trợ, 1 thiếu evidence bảng do converter bỏ `FLOAT SELECTED` (case 10 cũng có table bị bỏ nhưng paragraph thay thế đủ cho yes/no).
- [x] Ghi nhận strict ID-match có thể đánh giá thấp hệ thống; chỉ minh họa Hit@5 `54/74` → `60/74` nếu xác nhận sáu alternative. Không đổi gold, không gọi đây là Recall@5 hoặc human gold. Artifact `evaluation/qasper_evidence_label_audit_v1/`.

## Đánh giá evidence theo mức hỗ trợ câu trả lời (27/12/2026)

- [x] Chọn mẫu phân tầng 40/74 câu development v10: toàn bộ 20 strict-ID misses, và 20/54 strict hits chọn random seed 20261227. Đối chiếu annotation QASPER gốc và Top-5, kế thừa 16 case audit trước, bổ sung 24 case. Dùng Graphify tra luồng ranking.
- [x] AI-assisted review: trong nhóm strict misses 7/20 đủ hỗ trợ đáp án, 1 probable, 5 partial, 1 alternative interpretation, 1 unclear, 5 none. Nhóm strict hits 11/20 đủ hỗ trợ, 2 probable, 5 partial, 2 unclear. Ước lượng phân tầng cho 74 câu: sufficient `49.6%`, sufficient/probable `58.2%`, sufficient/probable/partial `83.2%`; official ID Hit@5 `73.0%`. Đây là các phép đo khác nhau, không sửa gold/không thay thế kết quả chính thức.
- [x] Case corpora trước đây Ontology cứu đúng gold ID nhưng Hybrid/MiniLM rank 1 đã có đoạn khác liệt kê đủ tên corpora; không tuyên bố Ontology mới làm câu này answerable. Lưu `evaluation/qasper_support_aware_audit_v1/` và giữ kết quả final/held-out đã khóa.

## MiniCheck Claim Recall (hoàn thành)

- [x] Chấm local MiniCheck-DeBERTa-v3-Large trên 74 development và 28 paper-disjoint replay, 231 claim được chuyển từ reference QASPER; cùng tập Top-5 đã lưu. Hybrid và Selective Ontology macro recall giống nhau `0.6145`; Hybrid 25+cross-encoder `0.6185` vs Result fact `0.6275` (1 win, 73 ties, 2 claim AS Reader/GA Reader, complete support đều 40/74). Replay `0.7369` và 19/28 complete ở cả hai, không có cải thiện lặp lại.
- [x] Lưu `evaluation/minicheck_claim_recall_v1/`; không thay đổi metric chính thức, code runtime hay final/held-out. Gold control và so sánh AI audit cho thấy bộ chấm tự động còn giới hạn, chưa có hiệu chỉnh người chấm độc lập.

- [x] Cải thiện query decomposition bằng guard question-only, audit replay 5 câu (2/5 → 5/5 khớp số điều kiện theo rubric AI), fixture 4/4. Thêm graph source-grounded, provenance quote, lọc 71 heuristic role trên 6 paper; audit extraction 0/18 tuple hợp lệ. Schema bắt buộc role giải quyết thiếu khóa nhưng 0/8 tuple qua kiểm tra quote/field trên 3 context. Giữ nguyên kết quả âm và final test cũ; chưa chốt cấu hình mới. Xem MULTIHOP_GRAPHRAG_METHOD.md và các artifact `multihop_*audit_v1`, `multihop_graph_quality_pilot_v1/v2`.
- [x] Replay v4 5 câu, cùng candidate pool 25: 5/5 fallback Hybrid+CE do single-target, Recall@5 constrained 0,29 = CE, Selective 0,38. 351 unit test đạt; Graphify đã cập nhật; hash final cũ giữ nguyên. Bước kỹ thuật tiếp theo: trích xuất span nguồn bằng chỉ số câu thay vì yêu cầu model chép quote, rồi đo trên câu multi-intent thực sự thuộc development.
- [x] Kiểm tra cơ chế extraction bằng sentence ID trên 3 context development, dùng Graphify. V3 0/12, hết lỗi chép quote; replay mở rộng span 2/12 qua kiểm tra cấu trúc và SHACL, cùng một context. Chưa phân biệt được token normal/short trong schema. Giữ nguyên mặc định và final test; chi tiết trong MULTIHOP_GRAPHRAG_METHOD.md.
- [x] Thử tiền xử lý metric/value/name candidates với Qwen3:4b trên 3 context development. 5/9 qua cấu trúc nhưng audit phát hiện gán nhầm vai trò; guard dataset role loại cả 9 khi replay. Chưa có cải thiện ngữ nghĩa được xác nhận, không dùng graph sai vào retrieval. Giữ model 4B và final test cũ. Chi tiết ở MULTIHOP_GRAPHRAG_METHOD.md.
- [x] Phân loại entity riêng rồi link bằng ID trên 6 context development. V1 0/17 target, v2 15/17; ba context khớp pilot cũ 2/8 → 7/8. V2 1/5 tuple qua cấu trúc nhưng sai ngữ nghĩa; rule replay loại tuple, 0 hợp lệ. Graphify cập nhật, giữ model 4B và final test cũ. Chi tiết trong MULTIHOP_GRAPHRAG_METHOD.md và các artifact multihop_typed_candidates_*.
- [x] Entity relation linking theo observation card và source alignment, Qwen3:4b; 3 source-labelled controls tăng 4/7 → 6/7 đúng, off-target 2 → 0. Replay 6 development: giữ Base 99.47, tách 99.16 prior và 3 F1 relative improvement. Chưa chứng minh retrieval end-to-end. Lưu hai pilot `multihop_anchored_relation_pilot_v1/v2`, cập nhật Graphify và giữ final test cũ.
- [x] Dựng graph 1 absolute + 3 relative (2/6 paper), đánh giá 22 development câu với pool 25. Hybrid+CE Recall@5 0,5265; graph candidate hòa, graph rerank combined 0,5189. Nhóm 7 câu có graph đã có candidate Recall@25=1,0, thêm 5 ứng viên/3 câu nhưng 0 gold mới; 1 câu thiếu gold thuộc paper chưa có graph. Artifact `multihop_rebuilt_graph_retrieval_v1/`, 372 kiểm thử đạt, Graphify cập nhật và final test cũ nguyên hash.
- [x] UPR Flan-T5-small trên 26 câu/14 paper development, cùng Hybrid-25 pool oracle. CE 0,6622; UPR 0,4859; CE+UPR RRF 0,6212 Recall@5. CPU warm CE 2,07s, UPR 5,16s/câu; 26/26 CE tái lập. Không có lợi ích cấu hình nhỏ, giữ kết quả âm, không tích hợp. Artifact `evaluation/upr_development_pilot_v1/`, 374 kiểm thử đạt, Graphify cập nhật và final test cũ nguyên hash.
- [x] Fine-tune MiniLM bằng 393 hard-negative pairs từ 131 câu/100 paper QASPER train chưa dùng, 20 paper internal chọn checkpoint epoch 2. GPU GTX 1650 train 41,36s. 74 câu development frozen pool: Recall@5 0,6441 → 0,6268, MRR 0,3995 → 0,4779, nDCG 0,4517 → 0,5003; Hit@1 16 → 26. CI95 cả ba delta chứa 0. Lưu `evaluation/minilm_hard_negative_development_v1/`; checkpoint local, không đổi runtime hoặc final. Graphify cập nhật; 376 kiểm thử đạt.
- [x] LTR pairwise logistic với MiniLM gốc + fine-tuned, đối chứng text-only / text+Ontology trên 74 câu cùng pool. Calibration 37 câu/31 paper, 34 có pair. V1 top-3 negatives bị sampling bias; replay all filtered negatives 836 pair: Recall@5 LTR text 0,6543, thêm Ontology 0,6475, delta -0,0068 CI95 [-0,0541;0,0417]. MRR 0,4525/0,4462, nDCG 0,4878/0,4846. So với fine-tuned Recall tăng nhưng MRR giảm; ontology chưa có additive gain. Lưu cả hai artifact, không đổi runtime/final. Graphify cập nhật; 379 kiểm thử đạt.
- [x] Multi-hop Agent experimental endpoint với 6 retrieval modes cùng budget, claim verification theo điều kiện và kiểm chứng kết luận/coverage; thiếu điều kiện có ID và citation riêng. Smoke Qwen3:4b v3 2 fixture: đủ evidence trả đúng với 2 nguồn, thiếu B từ chối đúng. V1–V3 artifact giữ cả lỗi. Không đổi `/ask` hoặc final; UI và independent 55 câu còn chờ đánh giá. Xem MULTIHOP_GRAPHRAG_METHOD.md.
- [x] Kiểm tra thêm câu development sau sửa guard: fallback Hybrid+CE, từ chối do evidence không đủ hỗ trợ so sánh. Lưu `multihop_agent_smoke_v4/`, chưa đánh giá independent. 387/387 kiểm thử đạt, Graphify cập nhật và SHA256 final cũ nguyên.
- [x] Đối chứng retrieval 55 paper độc lập với nhãn QASPER gốc chưa adjudicate, cùng pool 25/top-5: 45 answerable Hybrid+CE Recall/MRR/nDCG@5 0,4378/0,3970/0,3664; constrained 0,4378/0,4026/0,3679, hòa decomposition-only và ablation; Selective 0,3921/0,3756/0,3152. Fallback 47/55, constrained path 3/55; chưa chứng minh giá trị xếp hạng riêng của graph. Artifact evaluation/multihop_55_comparison_v1/. Answer Agent chạy trên evidence frozen riêng. 390 kiểm thử đạt, Graphify cập nhật, final cũ giữ nguyên hash.
- [x] Answer Agent 55/55, Qwen3:4b local, 120 lần xử lý unique, 0 lỗi thực thi. F1 toàn tập Hybrid+CE 0,2647; Selective 0,2868; decomposition 0,2627; graph constrained/unconstrained/no coverage 0,2445. 45 answerable F1 CE 0,1679 vs constrained 0,1655; 28 multi-evidence cùng 0,1776; từ chối đúng 7/10 vs 6/10. Graph gây thêm một false acceptance về interval video/audio; verifier nhầm 30 đoạn video thành interval của cả audio. Coverage dựa trên model verdict, chưa có adjudication. Lưu answer_cases/answer_summary tại evaluation/multihop_55_comparison_v1/, không đổi final.
