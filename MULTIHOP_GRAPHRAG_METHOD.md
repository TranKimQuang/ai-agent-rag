# Ontology-Constrained Multi-hop GraphRAG — thiết kế và protocol thử nghiệm

## Phạm vi

Hướng bổ sung sau mốc báo cáo 27/12/2026, theo phản hồi giảng viên. Giữ nguyên final test chính thức, các tham số Selective Ontology và runtime mặc định. Thí nghiệm sau đây tập trung vào lựa chọn tập bằng chứng chứ không tiếp tục tinh chỉnh trọng số re-ranking đã khóa.

## Thiết kế

1. Đồ thị theo từng paper. Tái sử dụng RDF của Ontology và Result Graph. Mỗi cạnh truy hồi lưu ID chunk tạo cạnh; cạnh từ heuristic chỉ là giả thuyết liên kết, không được coi là claim đã được chứng minh. Khi có tuple LLM, adapter kiểm tra quote và SHACL trước khi đưa vào đồ thị thực nghiệm. Kết quả có provenance đầy đủ được ưu tiên hơn heuristic; con số reliability là prior thiết kế.
2. Query decomposition nhận câu hỏi, không đọc gold evidence hoặc đáp án. Có bộ phân rã rule và tùy chọn Qwen3:4b với schema một đến bốn điều kiện. Câu hỏi đơn giản giữ câu hỏi nguyên bản. Các điều kiện do LLM sinh phải được đánh giá độc lập về độ đúng và đầy đủ.
3. Hybrid tạo 25 ứng viên, Top-5 Hybrid là seed ban đầu. Duyệt đồ thị tối đa ba bước, giữ hướng RDF gốc và chỉ cho phép cạnh có nguồn trong pool. Bản constrained ưu tiên Method, Model, Dataset, Metric, Task, mentionsConcept có kiểu tương ứng, resultUsesMethod, resultUsesModel, resultUsesDataset, measuredBy và hasEvidence. Bản không ràng buộc cho phép thêm liên kết paper/section và các mention khác. Không đi qua node số học chung.
4. Lựa chọn tối đa 5 chunk trong cùng pool. Đối với câu hỏi đơn giản, phương pháp mới fallback tới Hybrid + cross-encoder. Với multi-condition, tham lam bổ sung chunk theo điểm gộp.
5. Mỗi đường dẫn được phân tích cùng các nguồn cạnh. Phiên bản v2 chỉ cộng tín hiệu graph khi các chunk nguồn của đường dẫn đã có trong tập chọn hoặc là chunk ứng viên hiện tại. Đây vẫn là proxy, chưa phải kiểm chứng đáp án.

Công thức thử ban đầu:

```text
score(c | S) = 0.55 relevance(c)
             + 0.30 coverage_gain(c,S)
             + 0.10 relation_reliability(c,S)
             - 0.05 max_token_jaccard(c,S)

coverage_gain(c,S) = mean_i max(0, score_i(c) - max_{s in S} score_i(s))
```

Relevance và score_i là sigmoid của logit cross-encoder. Đây là tín hiệu xếp hạng, không phải xác suất entailment. Chênh lệch coverage đo bằng proxy cần được đối chiếu với rubric điều kiện do người chấm xác nhận. Các trọng số ở pilot được khai báo trước khi chạy, chưa tối ưu hay khóa cho final bổ sung.

## Xử lý bảng

Bản parquet QASPER cục bộ có caption và filename ảnh bảng/figure, không có ô số liệu. Converter trước bỏ FLOAT SELECTED. Packet mới lưu caption và định danh float riêng, đánh dấu không có cell (page=0 chỉ là sentinel, không phải trang PDF). Module table_evidence hỗ trợ đọc ô số có header, nhãn hàng, giá trị, trang và bounding box từ PDF có lớp text. Test bảng tổng hợp đã đạt; thử đọc bảng không có đường kẻ trong Lewis 2020 còn hạn chế, cần PDF gốc và kiểm tra thủ công 7 câu table trước khi đánh giá. Không giả lập con số từ caption.

## Đối chứng

- Hybrid + Cross-encoder.
- Selective Ontology hiện tại (reference native pool 20 trong pilot; tùy chọn --matched-selective đã có để dùng cùng pool 25 khi đánh giá chính thức).
- Query decomposition không graph.
- Multi-hop graph không ràng buộc Ontology.
- Ontology-constrained graph.
- Ablation bỏ coverage (cùng độ sâu và pool).

Pilot ban đầu chỉ đo retrieval. Đối chứng bổ sung 55 câu đã hoàn thành với cùng Hybrid-25/top-5, MiniLM gốc và Qwen3:4b cố định. Đã lưu retrieval, Answer F1, citation-ID precision proxy, condition coverage theo model, complete gold, latency và paired bootstrap theo paper. Review path correctness, citation support và điều kiện bởi người độc lập vẫn chưa hoàn tất.

## Tập bổ sung

`evaluation/multihop_graph_independent_review_v1/` gồm 55 câu/55 paper, không trùng ID paper từng xuất hiện trong JSON artifact đánh giá trước. Chọn trước khi chạy phương pháp: 28 ứng viên nhiều bằng chứng, 7 câu liên quan table/figure, 10 câu đơn giản, 10 natural unanswerable. Nhãn QASPER vẫn là reference gốc. CSV chưa có nhãn human, các câu nhiều bằng chứng chưa được xác nhận là multi-hop. Chờ người kiểm tra độc lập về đáp án, điều kiện, nguồn và đường đi; không dùng packet này để tuning.

## Trạng thái triển khai

- app/rag/multihop.py: đồ thị theo paper, truy hồi 2–3 bước, set selector.
- app/rag/query_decomposition.py: phân rã question-only bằng Qwen3 local.
- app/rag/table_evidence.py: đọc numeric cell với provenance PDF.
- app/ontology/multihop_results.py: adapter quote validation + SHACL, chưa chạy LLM extraction diện rộng.
- scripts/benchmark_multihop_graph.py: retrieval diagnostic có đối chứng.
- scripts/prepare_multihop_review.py: chọn packet review độc lập.

Đã tích hợp Answer Agent thử nghiệm tại POST /experiments/multihop/ask và xác minh từng điều kiện, báo ID còn thiếu. Endpoint dùng OLLAMA_SIMPLE_MODEL (mặc định Qwen3:4b) cho toàn bộ quy trình; đối chứng cố định 4B. /ask mặc định vẫn định tuyến 4B/8B và dùng Selective Ontology. Chưa tích hợp UI do kết quả 55 câu chưa chứng minh lợi ích riêng của graph. Review bảng và nhãn độc lập vẫn còn thiếu.


### Pilot thực tế

Các kết quả lần lượt nằm trong evaluation/multihop_graph_development_pilot_v1, v2 và v3. V1 Recall@5 0,4625 constrained so với 0,5725 CE (20 câu). V2 fallback rule do môi trường gọi local LLM. V3 Qwen3:4b chạy thành công, 5 câu, constrained/CE cùng Recall@5 0,29. Tập independent vẫn chưa chạy. Chưa khẳng định phương pháp cải thiện; ưu tiên kiểm tra đúng loại câu hỏi, độ độc lập của các điều kiện và chất lượng quan hệ.

### Kiểm soát phân rã và chất lượng đồ thị

- Query guard kiểm tra ý định nhiều điều kiện, khử điều kiện trùng, bảo toàn thực thể/định danh kỹ thuật và fallback nguyên câu nếu không chắc. Replay đúng 5 câu development v3: số điều kiện khớp rubric tự xây dựng tăng từ 2/5 lên 5/5; 4 fixture tổng hợp đạt 4/4 sau guard (trước guard 3/4). Đây là audit số điều kiện, chưa có nhãn độc lập về tính đầy đủ/ngữ nghĩa.
- `source_grounded=True` là chế độ đồ thị thử nghiệm. Cạnh mention cần có nhãn xuất hiện nguyên văn; role Result chỉ được duyệt khi có tuple qua kiểm tra quote và SHACL. Cạnh heuristic vẫn có thể dùng trong đối chứng không ràng buộc. Cạnh đã kiểm tra lưu nguồn, quote, loại provenance và chỉ nối trong cùng paper. Fixture xác nhận đường dẫn 2–3 bước và cách ly paper.
- Audit Qwen3:4b trên 6 context từ 6 paper development: 18 tuple bị loại do thiếu method/model, không có tuple hợp lệ. 71 cạnh heuristic role bị loại khỏi đường dẫn constrained; số cạnh đủ điều kiện từ 288 xuống 186 exact mention. Đây là kiểm tra điều kiện cấu trúc, chưa chứng minh độ chính xác ngữ nghĩa.
- Thử schema bắt buộc hai khóa method/model (cho phép null) trên đúng 3 context đầu: không còn lỗi thiếu cả hai role nhưng cả 8 tuple vẫn bị loại do quote sai hoặc trường không có trong nguồn. Không nới quy tắc quote. Kết quả cho thấy cần cải thiện cơ chế lấy trích dẫn trực tiếp từ span nguồn, kết hợp xác minh liên kết role–value; chưa đủ căn cứ tuyên bố graph cải thiện Recall.
- Artifact: `evaluation/multihop_decomposition_audit_v1/`, `evaluation/multihop_graph_quality_pilot_v1/`, `evaluation/multihop_graph_quality_pilot_v2/`. Không chạy tập độc lập 55 câu hoặc final test cũ.
- Replay retrieval v4 cùng 5 câu và pool 25: Selective reference Recall@5 0,38, Hybrid+CE 0,29, constrained graph 0,29. Guard xác định cả 5 câu chỉ có một mục tiêu nên 5/5 fallback Hybrid+CE. Kết quả này kiểm tra behavior fallback, không đánh giá lợi ích multi-hop thực sự. Artifact `evaluation/multihop_graph_development_pilot_v4/results.json`.

### Trích xuất bằng vị trí câu (development)

- Thêm chế độ tùy chọn `sentence_evidence`: Qwen chọn chỉ số câu bắt đầu/kết thúc; hệ thống lấy nguyên văn nguồn theo offset, kiểm tra khoảng 1–3 câu, tuple và SHACL. Có thể mở rộng tối đa 3 câu liền kề từ đoạn đã chọn để lấy đủ các trường, chỉ khi giá trị đã xuất hiện trong đoạn ban đầu. Không thay đổi chế độ extraction mặc định.
- Chạy lại đúng 3 context của graph quality v2. V2 chép quote: 0/8 tuple hợp lệ. V3 chọn câu: 0/12 tuple hợp lệ trước mở rộng, không còn lỗi chép quote; các lỗi còn lại là thiếu dataset, chọn sai/mỏng span hoặc liên kết trường chưa đủ căn cứ.
- Replay cơ chế mở rộng span trên 12 proposal đã lưu, không gọi lại LLM: 2/12 tuple qua kiểm tra nguồn và SHACL, thuộc một context (Tok+Enc Rel, En-It, BLEU 35.45 và 35.11). Hai giá trị ứng với token normal/short; schema hiện tại chưa biểu diễn rõ điều kiện biến thể, do đó đây chỉ là kết quả kiểm tra cấu trúc, chưa xác nhận độ đúng ngữ nghĩa hay lợi ích retrieval. Không tích hợp graph này vào Answer Agent hoặc final test.
- Artifact `evaluation/multihop_graph_quality_pilot_v3/` và `evaluation/multihop_graph_quality_span_replay_v1/`. Phân biệt lần chạy model thật với replay deterministic. Cần đánh giá độc lập về liên kết method–metric–value và điều kiện thí nghiệm trước khi dùng cạnh mới cho truy hồi.

### Tiền xử lý ứng viên cho Qwen3:4b

- Chế độ thử nghiệm `CandidateResultExtractor` lọc cửa sổ tối đa 3 câu dựa trên metric và numeric token; chuẩn bị các danh sách giá trị/chỉ số và gợi ý tên từ văn bản/Ontology. Mỗi câu gốc được gửi một lần, model chọn ID cửa sổ, chỉ số và giá trị, rồi gán vai trò. Hậu kiểm lấy quote nguyên văn và kiểm tra SHACL. Không đổi model hay cấu hình runtime.
- Pilot cùng 3 context development (`evaluation/multihop_graph_quality_candidate_pilot_v1/`): 5/9 tuple qua kiểm tra cấu trúc, so với trước 2/12 sau mở rộng span. Rà soát ngữ nghĩa 5 tuple cho thấy lỗi gán QALD là dataset dù đoạn nguồn chỉ nói hệ thống; gán 59.2% cho DQA dù đó là kết quả QALD; gán En-It là model, LR/BLEU là dataset. Các tuple này không đủ tin cậy và graph pilot không dùng cho retrieval.
- Thêm gợi ý dataset có dấu hiệu vai trò trực tiếp hoặc nhãn Dataset trong Ontology tĩnh. Replay đúng 9 proposal đã lưu: 0/9 qua kiểm tra cuối; context thứ ba có InCar dataset nhưng model vẫn gán tên chung. Chế độ này có thể giảm coverage do yêu cầu dataset explicit; chưa có bằng chứng cải thiện chất lượng graph. Artifact replay `evaluation/multihop_graph_quality_candidate_role_replay_v1/`. Không chạy final hay tập độc lập 55 câu, không đo riêng latency/RAM. Nút thắt chuyển sang nhận diện vai trò và liên kết ứng viên với điều kiện thực nghiệm.

### Tách phân loại thực thể và liên kết kết quả

- `TypedCandidateExtractor` là thử nghiệm hai giai đoạn độc lập. Giai đoạn 1 phân loại Method, Model, Dataset và Evaluation Context (ngôn ngữ, domain, task, điều kiện), giữ span nguồn; giai đoạn 2 chỉ chọn ID đã phân loại cùng metric/value, chỉ thực hiện khi cửa sổ có dataset và method/model hợp lệ. Dataset cần cue rõ hoặc nhãn Dataset Ontology tĩnh. Không đổi runtime.
- Mẫu 6 context development từ pilot v1, rubric 17 tên/role AI tự xây dựng trước chạy. Phân loại tự sinh tên v1: 0/17 target đúng; model thường đưa từ chung 'model', 'dataset' làm label. Phân loại bằng candidate ID v2: 15/17 target đúng, 1 target bị gán thêm role sai sau grounding. Trên 3 context trùng với candidate pilot cũ, số target đúng từ 2/8 (tất cả proposal cũ) lên 7/8; đây là so sánh coverage target nhỏ, không phải accuracy toàn bộ thực thể. Có các ứng viên dư, ví dụ BLEU bị gọi là method, tên bị tách nhỏ và 'our' bị gọi là model.
- V2 chỉ 2/6 context đủ điều kiện gọi linker; 1/5 proposal qua cấu trúc/SHACL nhưng sai ngữ nghĩa (gán 2.5% cho BLEU thay vì F1, model 'our'). 4/5 bị chặn vì dùng ID model vào trường method. Bổ sung guard loại tên chung, metric giả làm thực thể, metric không khớp câu chứa value. Rule replay giữ 15/17 target nhưng loại tuple sai duy nhất, 0 tuple đủ căn cứ. Không dùng TTL thử nghiệm cho retrieval.
- Artifact: `evaluation/multihop_typed_candidates_pilot_v1/`, `evaluation/multihop_typed_candidates_pilot_v2/`, `evaluation/multihop_typed_candidates_guard_replay_v1/`. Chưa có nhãn độc lập hoặc bằng chứng cải thiện Recall; final test và packet 55 câu giữ nguyên. Nút thắt chuyển từ sinh tên thực thể sang liên kết chính xác entity–metric–value trong điều kiện cụ thể.

### Entity Relation Linking theo giá trị và cú pháp nguồn

- `AnchoredRelationLinker` tách từng observation card có metric duy nhất xuất hiện trong câu chứa giá trị; chỉ cho chọn approach/dataset ID có mặt trong cửa sổ tối đa 3 câu. Code tự ánh xạ role method/model, loại numeric identifier và uncertainty token, giữ relative improvement và prior work riêng khỏi tuple absolute. `source_alignment` tùy chọn ràng buộc thêm cú pháp from–to, respectively và nhãn dataset sau giá trị; loại approach chỉ xuất hiện ở vế prior-work. Chưa tích hợp runtime.
- Hai pilot chạy cùng input: 6 development context với entity predictions đã lưu từ v2 (không gọi lại classifier) và 3 context result-rich cũ với entity labels đọc từ nguồn trước chạy (control cô lập relation linker, rubric 7 tuple tự xây dựng; không phải human gold hay đánh giá end-to-end). V1 card-based: control đúng 4/7, 2 off-target; v2 thêm source alignment: đúng 6/7, 0 off-target. Cả hai tạo 6 tuple structural trên control. Case còn thiếu 86.44 F1 của Test B do model sinh condition `CoNLL Test B` không xuất hiện nguyên văn, nên bị loại.
- Frozen development: v1 tạo 2 tuple structural nhưng đảo Base/HMM-SVM; v2 giữ đúng Base–Dutch–accuracy 99.47, đưa 99.16 HMM-SVM vào prior work. 3 giá trị 2.5%, 1.8%, 3.5% được nhận diện là F1 improvement, giữ domain tương ứng ở artifact và chưa chuyển thành absolute metric. Giá trị 94.9 Manipuri bị bỏ qua vì thiếu model hiện diện trong cửa sổ; không suy diễn từ câu xa hơn. Kết quả cho thấy tiến bộ trong liên kết cục bộ, chưa chứng minh tăng Recall hoặc chất lượng graph toàn tập.
- Artifact `evaluation/multihop_anchored_relation_pilot_v1/` và `evaluation/multihop_anchored_relation_pilot_v2/`. Final test cũ và tập độc lập 55 câu chưa chạy lại; không dùng các graph pilot làm kết quả production.

### Dựng lại đồ thị và đánh giá retrieval

- `benchmark_rebuilt_evidence_graph.py` chỉ dùng 6 context development đã replay trong relation pilot v2; loại ba control có entity source-labelled. Tạo RDF riêng gồm 1 absolute Result (Base–Dutch–accuracy 99.47) và 3 RelativeResult (InCar, F1, improvement 2.5/1.8/3.5%, condition phân biệt domain); giữ prior-work HMM-SVM ngoài graph. `relative_evidence_graph` kiểm tra chính xác value–condition, metric và dataset trong nguồn; không gán approach vì attribution của framework/Gumbel-Softmax còn mơ hồ. RelativeResult không có `metricValue` tuyệt đối. Graph paper-scoped, route cần ít nhất một cạnh result có provenance.
- Matched-budget trên 22 câu development của 6 paper, 7 câu thuộc 2 paper có graph, 15 câu thuộc 4 paper còn lại. Hybrid pool 25, Top-5, seed 5, đồ thị sâu tối đa 3, thay tối đa 5 ứng viên cuối pool. CE giống nhau; reranking graph thử trọng số 0,05 cố định. Bỏ qua fallback single-intent chỉ trong chẩn đoán để cô lập tác động graph; không đổi runtime.
- Recall@5 toàn bộ 22: Hybrid/Selective 0,5341; Hybrid+CE 0,5265; absolute graph cùng pool 0,5265; combined graph cùng pool 0,5189; combined candidate + CE 0,5265. Trên 7 câu có graph: Hybrid/Selective 0,6429; Hybrid+CE 0,7619; absolute graph 0,7619; combined graph 0,7381; combined candidate + CE 0,7619. MRR/nDCG graph combined cũng giảm nhẹ so với CE trên nhóm 7.
- 7/7 câu graph-covered có path; 3/7 câu tìm 5 candidate mới nhưng 0/5 là gold theo ID. Candidate Recall@25 của nhóm graph-covered đã 1,0 trước graph. Chỉ một câu trong nhóm 15 thiếu gold trong pool (`What corpora is used?`, 1911.03154), paper này chưa có relation graph. Graph cùng pool làm mất 1 gold ở câu hỏi baseline systems do ưu tiên đoạn relative result có liên quan dataset/metric nhưng không có căn cứ trả lời baseline. Như vậy lợi ích retrieval chưa được chứng minh dù chất lượng quan hệ cải thiện; nút thắt trong mẫu có graph chủ yếu là ranking/evidence relevance, thêm coverage ở paper chưa có quan hệ cần được đánh giá riêng.
- Artifact `evaluation/multihop_rebuilt_graph_retrieval_v1/` gồm TTL absolute/combined, audit nguồn, cases/rankings/path và summary. Không chạy final test cũ hoặc packet 55 câu; không tích hợp graph thử nghiệm.

### UPR question-likelihood reranking (development pilot)

- Triển khai `app/rag/upr.py` tính mean log probability của token câu hỏi bằng teacher forcing trên từng passage, Flan-T5-small `google/flan-t5-small` revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`, CPU 4 threads, batch 8, input tối đa 512 token, sử dụng checkpoint safetensors. Phương pháp tham khảo Sachan et al., EMNLP 2022, https://aclanthology.org/2022.emnlp-main.249/ . Checkpoint nhỏ là lựa chọn phù hợp phần cứng, khác model lớn trong paper; chưa kiểm tra Flan-T5-base hoặc T0.
- Mẫu cố định 26 câu/14 paper từ development 74, seed 20261230, không chọn theo lỗi hay gold. Replay cùng Hybrid-25 pool của oracle, 613 cặp, 0 passage bị truncation ở 512 token, 46 reference chunk instances trong pool. CE tái lập đúng 26/26 ranking cũ. Artifact `evaluation/upr_development_pilot_v1/` gồm manifest, raw scores/rankings và summary.
- Kết quả Recall@5/MRR@5/nDCG@5: Hybrid 0,6333/0,4436/0,4551; MiniLM CE 0,6622/0,4788/0,5069; UPR 0,4859/0,3327/0,3527; CE+UPR RRF 0,6212/0,3756/0,4265. Candidate recall 0,9103. UPR vs CE 2 win, 15 tie, 9 loss; fusion 3 win, 19 tie, 4 loss. Paired paper-cluster bootstrap 10k: UPR delta -0,1763 CI95 [-0,3506, 0,0000]; fusion delta -0,0410 CI95 [-0,1733, 0,0793]. Mẫu nhỏ, không kết luận thống kê tổng quát.
- Warm CPU timing, loại câu đầu: CE trung bình 2,07s/câu, UPR 5,16s/câu trên cùng pool. Fusion thêm UPR làm tăng latency. Kiểm tra lỗi: câu baseline Entity-GCN UPR ưu tiên đoạn error analysis có tên mô hình nhưng không liệt kê baseline; câu rare words UPR ưu tiên mô tả impact của filter ratio trong khi gold định nghĩa từ hiếm. UPR vẫn có thể ưu tiên topical evidence; kết quả không ủng hộ tích hợp cấu hình này. Không đổi runtime, không chạy final/independent test. 374 kiểm thử đạt và Graphify cập nhật.

### Fine-tune MiniLM với hard negatives từ QASPER train

- Xây tập paper-disjoint từ source QASPER train local, loại tất cả paper ID xuất hiện trong JSON evaluation/results trước đó (bao gồm final và packet độc lập 55 câu). 134 paper answerable chưa từng dùng; chọn seed 20261230 100 paper train + 20 internal validation, 14 paper chưa chọn. 131 câu train, 21 câu internal, 393 hard-negative pairs từ Hybrid-25 cùng paper. Loại gold, đoạn liền kề, near-duplicate, ứng viên chứa answer span; bỏ câu có evidence chưa ánh xạ. Nhãn âm vẫn là weak negatives, không phải human verified.
- Fine-tune MiniLM-L6-v2 revision `233902d25c440f23af6f7d6e94d2946bac0bee0a` bằng pairwise logistic loss, batch 4 pairs, max tokens 512, AdamW lr 2e-5, 2 epoch FP32 trên GTX 1650 4GB. Train khoảng 41,36s, peak allocated GPU 1,021 GB (không phải toàn VRAM sử dụng). Checkpoint epoch 2 chọn bằng internal Recall@5, thứ tự tie MRR, trước khi chạy development. Internal 21 câu Recall@5 0,7222 → 0,7778.
- Đánh giá đúng 74 câu development/20 paper, giữ nguyên pool Hybrid-25 từ oracle và tái lập 74/74 baseline ranking. Baseline vs fine-tuned Recall@5 0,6441 → 0,6268; MRR@5 0,3995 → 0,4779; nDCG@5 0,4517 → 0,5003. Hit@1 16 → 26, Hit@5 54 → 51, complete evidence 42 → 42. Recover 8 câu hit@5 nhưng mất 11. Recall win/tie/loss 12/49/13. Candidate recall 0,9387. GPU warm median 0,1607s → 0,1610s/câu (same model architecture).
- Paired bootstrap theo paper 10k: Recall delta -0,0173 CI95 [-0,1235, 0,0974]; MRR +0,0784 CI95 [-0,0060, 0,1706]; nDCG +0,0486 CI95 [-0,0334, 0,1375]. Tín hiệu cải thiện thứ hạng đầu tiên, chưa có bằng chứng thống kê hoặc lợi ích Recall@5 ổn định. Không thay model production hay thông số final. Hợp lý để đánh giá tiếp trên một tập paper-disjoint được khóa riêng, hoặc so sánh feature Ontology trên chính checkpoint đã khóa.
- Artifact `evaluation/minilm_hard_negative_development_v1/`, checkpoint local `output/model-cache/minilm-hard-negatives-v1/best-checkpoint` (ignored by git), SHA256 model `be16a842ea7ac2d55c9646e6736374c29d9da6ecf1c48a6d828729648d8568cf`. Dataset cặp huấn luyện được lưu ID, các paragraph lấy lại từ source local. Final test cũ và independent packet 55 câu chưa chạy lại.

### Learning-to-Rank kết hợp MiniLM fine-tuned và đặc trưng Ontology

- Mô hình pairwise LogisticRegression L2 C=1 học chênh lệch feature positive–negative, cân bằng theo câu hỏi; giữ chung 25 candidate và hai checkpoint MiniLM gốc/fine-tuned. Feature text gồm điểm CE chuẩn hóa theo query, thứ hạng Hybrid và token overlap. Ontology gồm score_context, relation score, result-context, exact concept overlap, requested entity type match và heuristic result path. Không dùng gold trong feature extraction.
- Calibration 37 câu/31 paper (34 câu có pair hợp lệ), bao gồm internal split của MiniLM (từng dùng chọn checkpoint, chưa dùng update weight) và 14 paper answerable mới từ QASPER train. Không trùng paper train MiniLM, 74 development, final, packet độc lập 55. Hai model LTR dùng cùng cặp/calibration. Không chọn checkpoint hay hệ số theo development.
- LTR v1 lấy 3 hard negatives/câu: 129 pair, Recall@5 text 0,3462, text+Ontology 0,2827. Calibration coefficient Hybrid rank âm -3,1415 cho thấy bias lấy nhãn âm đứng cao; kiểm tra lại bằng toàn bộ weak negatives đủ điều kiện trong pool, giữ feature và dữ liệu cố định (deterministic replay, 836 pair/34 câu). Đây là kiểm soát sampling, lưu cả v1 và replay.
- Replay all-negatives trên 74 development/20 paper: MiniLM gốc Recall/MRR/nDCG 0,6441/0,3995/0,4517; MiniLM fine-tuned 0,6268/0,4779/0,5003; LTR text 0,6543/0,4525/0,4878; LTR text+Ontology 0,6475/0,4462/0,4846. Hit@1 tương ứng 16/26/22/21. Tái lập chính xác 74/74 ranking cả hai checkpoint. LTR text cải thiện Recall so với fine-tuned (+0,0275), CI95 [-0,0479;0,0975]. Ontology ablation delta -0,0068 CI95 [-0,0541;0,0417]; win/tie/loss 2/70/2. Chưa có bằng chứng Ontology tăng hiệu quả khi học weights.
- Feature ontology_score khác 0 ở 19/74 câu, result_context 9/74, exact overlap 7/74, requested type match 17/74, result_path 20/74. Learned weights có requested type +1,904 và exact overlap +0,774; composite score -1,443 và relation -0,515, các feature tương quan và tập calibration nhỏ nên không suy luận nhân quả. Một phần phủ thấp giải thích vì sao tác động thực tế hiếm. Không đổi runtime, giữ model CE fine-tuned và base như thí nghiệm riêng.
- Artifact `evaluation/ontology_ltr_development_v1/` và `evaluation/ontology_ltr_all_negatives_replay_v1/` gồm calibration IDs/features, hệ số, 74 rankings, bootstrap. Đồ thị feature chỉ là tín hiệu heuristic đã có, không gọi đó là fact đã xác minh. Final test cũ và independent packet 55 câu chưa chạy lại.

### Tích hợp Answer Agent kiểm chứng từng điều kiện

- `MultiHopRetriever` dùng Hybrid pool 25, tối đa 5 chunk, CE shared; 6 mode Hybrid+CE, Selective, decomposition, unconstrained graph, constrained graph, ablation bỏ coverage. Đồ thị theo paper, đường dẫn 2–3 bước; nguồn path phải nằm trong tập chọn. Query đơn fallback CE. Guard chặn scope mới (dataset/benchmark/metric cụ thể) do model tự thêm.
- `MultiHopQuestionAgent` sinh LocalAnswer riêng theo từng điều kiện từ cùng evidence set, dùng `OllamaClaimSupportVerifier` kiểm tra từng claim và citation. Thiếu điều kiện → refusal có ID, reason, riêng các condition đã được hỗ trợ. Khi mọi condition được xác minh, Qwen tổng hợp với condition IDs, code tự ánh xạ citation từ claim đã xác minh; kiểm tra toàn bộ claim của kết luận và condition coverage/consistency. Graph path riêng khỏi evidence_path truyền vào verifier để tránh xem cạnh heuristic là claim đã chứng minh.
- Runtime thử nghiệm `POST /experiments/multihop/ask`, dùng active PDF, Qwen3:4b mặc định, cache/default Answer Agent cũ giữ nguyên; reject document stale. Chưa tích hợp UI. API live chỉ có exact mention/ontology index hiện có, offline retriever có thể nhận validated graph; automatic result extraction/table cell toàn PDF còn hạn chế.
- Smoke Qwen3:4b v1 trên 2 fixture + 1 development: verifier đôi lúc trả boolean false dù reason khẳng định hỗ trợ; câu development bị thêm benchmark không được hỏi. V2 bổ sung prompt quyết định rõ ràng (opt-in, verifier mặc định không đổi): fixture đủ evidence 2/2 condition được support nhưng synthesis có citation sai; fixture thiếu 1/2 được support và báo thiếu B. V3 synthesis chọn condition IDs để code tự gắn citation: fixture 91% vs 88% trả đúng kết luận Model A hơn Model B, 2 citation, coverage 2/2; fixture thiếu B từ chối đúng, giữ condition A support và missing B. Latency end-to-end kiểm soát khoảng 57,4s đủ và 12,0s thiếu (bao gồm indexing); chưa tối ưu.
- Artifact `evaluation/multihop_agent_smoke_v1/`, `multihop_agent_smoke_v2/`, `multihop_agent_smoke_v3/`. Kiểm thử fixture có đề bài tổng hợp tự xây dựng, không thay thế benchmark QASPER. Chưa chạy packet 55 câu; cần kiểm tra độc lập nhãn, bằng chứng bảng và đánh giá đầy đủ trước khi khẳng định hiệu quả. Final test cũ giữ nguyên.
- Smoke v4 replay câu development sau sửa guard/verifier/synthesis: không còn đưa thêm benchmark vào subquestion; fallback Hybrid+CE khi phân rã không đủ điều kiện khác biệt. Agent từ chối vì citation về conditional MLM không hỗ trợ so sánh hiệu năng với objective gốc. Đây là ca chưa trả lời được, không chứng minh phương pháp đạt chất lượng trên QASPER.
  Gold `qasper:1812.06705:s8:p6` nằm trong Hybrid-25 nhưng vắng mặt trong 5 đoạn được chọn; đây là lỗi evidence ranking ở lượt replay, không phải gold ngoài pool.

### Đối chứng trên 55 câu/paper độc lập (nhãn QASPER gốc)

- Tập frozen 55 paper gồm 28 câu ứng viên multi-evidence, 7 câu bảng, 10 câu đơn và 10 câu unanswerable; 55/55 chưa có adjudication độc lập. So sánh 6 mode cùng Hybrid-25, CE gốc và top-5; không điều chỉnh tham số sau khi chạy. Chỉ index paragraph có trang; float chỉ có caption, giữ gold ID bảng khi tính strict retrieval.
- 45 câu answerable: Hybrid+CE Recall/MRR/nDCG@5 = 0,4378/0,3970/0,3664; Selective = 0,3921/0,3756/0,3152; decomposition, unconstrained, constrained và constrained bỏ coverage đều = 0,4378/0,4026/0,3679. Complete gold@5 = 11/45 cho Hybrid+CE và cả bốn mode mới, 10/45 cho Selective. Candidate Recall = 0,8048.
- Constrained so với Hybrid+CE: delta Recall = 0,0000, CI95 [0;0]; so với Selective = +0,0458, CI95 [-0,0630;0,1484]. Không chứng minh lợi ích riêng của graph: decomposition-only hòa constrained, cả hai fallback 47/55; unconstrained có path ở 4 câu, constrained ở 3 câu. Không có validated result triples của các paper mới, path correctness chưa có nhãn độc lập.
- Recall@5 Hybrid+CE và constrained đều 0,4878 trên 38 câu paragraph, 0,4477 trên 28 ứng viên multi-evidence, 0,6000 trên 10 câu đơn, 0,1667 trên 7 câu bảng. Kết quả bảng chịu giới hạn dữ liệu đầu vào.
- Artifact frozen: evaluation/multihop_55_comparison_v1/ (manifest, retrieval_cases, retrieval_summary); bước Answer Agent dùng đúng evidence đã lưu, Qwen3:4b và claim verifier. Kết quả retrieval đã hoàn thành; kết quả answer được ghi riêng.
- Graphify cập nhật và 390/390 kiểm thử đạt. SHA256 final cũ giữ nguyên 2a69d4709d4d2e2af98ab3cc58a6762f6c6aee8529e81a09a848f52c1b794796.
- So sánh thứ tự ID thực tế: constrained khác Hybrid+CE ở 4/55 câu, khác decomposition-only ở 1/55 câu (câu unanswerable về khoảng thời gian trích xuất video/audio frames, không có gold ID). Do đó trên 45 câu có đáp án, graph không đem lại thay đổi evidence selection so với decomposition-only.

#### Kết quả Answer Agent và claim-level verification (hoàn thành)

- 55/55 câu, 120 lần xử lý khác nhau (tái sử dụng kết quả khi evidence và conditions giống nhau), Qwen3:4b local, 0 lỗi thực thi. Cả 6 mode qua cùng pipeline verifier; đây là đối chứng retrieval/coverage, chưa đo tác động độc lập của claim verifier so với không verifier.
- Answer F1 toàn tập (quy ước refusal đúng trên unanswerable = 1): Hybrid+CE 0,2647; Selective 0,2868; decomposition 0,2627; unconstrained, constrained và bỏ coverage đều 0,2445. Trên 45 answerable lần lượt 0,1679/0,1505/0,1655/0,1655/0,1655/0,1655. Trên 28 ứng viên multi-evidence, Hybrid+CE và 4 mode mới 0,1776; Selective 0,1344.
- Từ chối đúng theo nhãn gốc trên 10 unanswerable: Hybrid+CE 7/10, Selective 9/10, decomposition 7/10, 3 mode graph 6/10. Citation-ID precision trung bình toàn tập Hybrid+CE 0,2152, Selective 0,1697, 4 mode mới 0,2152 (refusal/no citation được tính 0); đây là proxy theo gold ID. Complete condition coverage theo model verdict 24/55, 20/55, 24/55, 25/55, 25/55, 25/55; không có human gold cho condition/citation support.
- Paired bootstrap delta F1 constrained minus Hybrid+CE -0,0201, CI95 [-0,0585;0]; minus Selective -0,0422, CI95 [-0,1281;0,0369]; minus decomposition -0,0182, CI95 [-0,0545;0]. Không có additive gain đã chứng minh.
- Case video/audio (paper 1812.07023): graph trả “30” cho cả hai condition. Citation chỉ ghi 30 đoạn video cách đều, không cho interval audio và không xác định thời lượng interval. Verifier chấp nhận cả hai claim và synthesis coverage 1,0. Đây là ví dụ lỗi support/role/quantity cụ thể, không phải chỉ lỗi gold ID. Giữ lại case âm, không chỉnh trên packet này.
- Lưu answer_cases.json và answer_summary.json tại evaluation/multihop_55_comparison_v1/. Không thay đổi final test, vẫn cần adjudication độc lập cho packet.
