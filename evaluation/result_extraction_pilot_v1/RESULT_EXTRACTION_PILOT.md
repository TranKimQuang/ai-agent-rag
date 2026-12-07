# Pilot trích xuất Result Graph bằng LLM local và SHACL

## Mục tiêu và phạm vi

Pilot này kiểm tra khả năng trích xuất tuple có cấu trúc
`Method/Model – Dataset – Metric – Value – Evidence` từ bài báo mới, sau đó ánh
xạ sang RDF và kiểm tra cấu trúc bằng SHACL. Pilot không sử dụng final split của
thí nghiệm retrieval và không thay đổi bất kỳ kết luận final nào đã công bố.

Dữ liệu gồm 15 đoạn thuộc 5 paper chưa xuất hiện trong các JSON đánh giá hiện
có. Các đoạn được chọn có chủ đích từ phần Results/Experiments/Evaluation và có
metric, số và chiều thực nghiệm. Vì vậy đây là mẫu result-rich, không đại diện
cho toàn bộ QASPER. Nguồn là AllenAI QASPER official v0.1; hash và quy tắc chọn
nằm trong `selection_manifest.json`.

## Pipeline

1. `qwen3:4b` chạy local qua Ollama, temperature 0 và JSON schema.
2. Mỗi tuple phải có dataset, metric, numeric value, evidence quote và ít nhất
   một trong method/model.
3. Evidence phải là chuỗi con nguyên văn và phải chứa trực tiếp các trường đã
   trích xuất.
4. Candidate chứa placeholder như `BIBREF1`, dataset chỉ là kích thước mẫu hoặc
   kết quả được báo cáo rõ là của cited prior work bị loại.
5. Candidate hợp lệ được chuyển thành RDF và kiểm tra bằng
   `ontology/result_extraction_shapes.ttl`.

SHACL chỉ kiểm tra graph đúng cấu trúc; SHACL đạt không chứng minh tuple đúng về
ngữ nghĩa.

## Kết quả kỹ thuật hiện tại

- Run v1: 15 context, 7 context chạy qua validation, 16 tuple; kết quả này cho
  thấy nhiều false extraction và chỉ được giữ để phân tích lỗi.
- Run v2: 15/15 context được xử lý, 37 candidate trước tái xác thực.
- Validation v2.1 offline, không gọi lại LLM: giữ 2 tuple, loại 35 candidate,
  15/15 context graph đạt SHACL (bao gồm graph rỗng).
- Đã có vòng **AI-assisted self-adjudication** cho toàn bộ 15 context: 18 tuple
  tham chiếu tạm thời. Validation v2.3 tốt nhất hiện tại đạt exact-tuple
  precision `1,000`, recall `0,278`, F1 `0,435`; slot-micro precision `1,000`,
  recall `0,284`, F1 `0,442`.
- Một người đã rà soát đủ 15 context trong phiếu có hiển thị đề xuất AI. Reference
  sau rà soát có 15 tuple; v2.3 đạt exact precision `1,000`, recall `0,333`, F1
  `0,500` và slot F1 `0,506`.
- Đây là **human review của đề xuất AI**, không phải blind independent human gold.
  Context viết `accuracy of 84.2% F1 score` được đánh dấu không chắc và loại theo
  quy tắc bảo thủ vì metric không xác định rõ từ đoạn văn.

Validation v2.3 giữ 5 tuple và cả 5 đều khớp reference tự chấm. Evidence span
đa câu cùng bước chuẩn hóa vai trò tăng exact F1 từ `0,200` lên `0,435` so với
v2.1, nhưng vẫn bỏ sót 13/18 tuple tham chiếu tạm thời.

Rerun Qwen3:4b bằng prompt v3 mất khoảng 783 giây nhưng vẫn chỉ giữ 2 tuple và
F1 `0,200`; đây là negative result cho thấy prompt-only chưa giải quyết được lỗi
gán vai trò entity của model 4B.

## Artifact chính

- `pilot_contexts.json`: 15 context đã khóa.
- `selection_manifest.json`: nguồn, hash, exclusion và quy tắc chọn.
- `run_v2_qwen3_4b/`: output nguyên bản của protocol v2 và nhật ký candidate.
- `run_v2_1_validated/`: output sau deterministic validation v2.1; đây là đầu
  vào cần dùng để chấm.
- `run_v2_1_validated/manual_gold_template.csv`: phiếu tạo gold độc lập.
- `run_v2_1_validated/manual_gold_ai_assisted.csv`: reference tự chấm có AI hỗ
  trợ; không được gọi là human gold.
- `run_v2_1_validated/human_review_decisions.json`: 15 quyết định đã chuẩn hóa,
  gồm trạng thái và quy tắc xử lý context mơ hồ.
- `run_v2_1_validated/manual_gold_human_reviewed.csv`: reference đã có người rà
  soát đề xuất AI; trường metadata ghi `independent_human_gold=False`.
- `run_v2_1_validated/AI_ASSISTED_REVIEW.md`: kết quả, diễn giải và điểm cần
  người có chuyên môn xác nhận.
- `run_v2_1_validated/ai_assisted_score.json`: metric machine-readable của vòng
  tự chấm.
- `run_v2_3_multisentence_role_validated/`: bản development tốt nhất hiện tại,
  tái xác thực offline cùng 37 candidate đã khóa.
- `run_v2_3_multisentence_role_validated/HUMAN_REVIEWED_SCORE.md`: metric v2.3
  trên reference đã có người rà soát.
- `run_v3_qwen3_4b/`: rerun prompt v3 được giữ như negative result.
- `VALIDATION_COMPARISON.md`: so sánh v2.1, v2.2, v2.3 và prompt v3.
- `run_v2_1_validated/prediction_review.csv`: prediction để đối chiếu sau khi
  gold đã được khóa.
- `run_v2_1_validated/rejected_predictions.csv`: candidate bị loại và lý do.
- `run_v2_1_validated/result_graph.ttl`: graph RDF đã lọc.
- `run_v2_1_validated/shacl_report.txt`: báo cáo SHACL từng context.

## Cách hoàn tất Precision/Recall/F1

1. Người chấm chỉ mở `manual_gold_template.csv`, đọc `context_text` và chưa xem
   prediction.
2. Với mỗi context, điền `gold_has_result_1_or_0`:
   - `0` nếu không có tuple đầy đủ của bài hiện tại;
   - `1` nếu có, rồi điền các trường và exact evidence quote. Nếu có nhiều tuple,
     thêm nhiều dòng cùng `context_id`.
3. Khóa file gold rồi mới mở `prediction_review.csv` để phân tích lỗi.
4. Chạy:

```powershell
python -m scripts.score_result_extraction_pilot `
  --predictions evaluation/result_extraction_pilot_v1/run_v2_1_validated/predictions.json `
  --gold evaluation/result_extraction_pilot_v1/run_v2_1_validated/manual_gold_completed.csv `
  --output-json evaluation/result_extraction_pilot_v1/run_v2_1_validated/metrics.json `
  --output-md evaluation/result_extraction_pilot_v1/run_v2_1_validated/METRICS.md
```

Script từ chối chấm nếu thiếu context, thiếu nhãn 0/1, evidence không phải chuỗi
con nguyên văn hoặc file kết quả đã tồn tại. Báo cáo gồm exact-tuple và slot-level
micro Precision/Recall/F1.

## Giới hạn cần báo cáo

- Mẫu nhỏ và được chọn result-rich.
- Model local 4B thường nhầm system với dataset, lấy sample size làm dataset,
  hoặc dựa vào placeholder citation.
- Local validation ưu tiên precision nên có thể làm giảm recall, nhất là khi
  thông tin nằm trong bảng hoặc nhiều câu tách rời.
- Blind independent human gold chưa hoàn thành. Có thể báo cáo metric
  human-reviewed ở trên nếu ghi đúng quy trình người chấm đã nhìn thấy đề xuất AI.
