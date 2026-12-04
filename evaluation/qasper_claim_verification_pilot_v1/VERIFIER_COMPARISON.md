# Pilot so sánh whole-answer và claim-level verifier

## Thiết kế

- Chọn trước 8 QASPER paper mới, không trùng paper xuất hiện trong các JSON
  đánh giá hiện có.
- Chọn 8 câu answerable và 4 natural-unanswerable, không nhìn output model.
- Retrieval cố định ở `hybrid_selective_ontology`; model sinh là `qwen3:4b`.
- Chạy một lượt `off` để đóng băng chính xác LocalAnswer (claim, sentence ID) và
  ba evidence chunk đã đưa cho model.
- Chạy whole-answer và claim-level verifier trên cùng frozen generation; không
  sinh lại câu trả lời giữa hai verifier.

Artifact chính:

- `qasper_claim_verification.json` và `source_papers.json`: tập đã khóa.
- `frozen_base/qasper_answer_evaluation_20261203T025405Z.json`: generation và
  evidence đóng băng.
- `frozen_verifier_comparison.json`: verdict và lý do của cả hai verifier.

Hai thư mục `whole/` và `claim/` là lượt thăm dò trước khi protocol frozen được
áp dụng. Không dùng chúng làm kết quả so sánh chính.

## Kết quả

Trong 12 câu, 6 câu bị evidence gate chặn trước generation và 6 câu có frozen
answer để hai verifier đánh giá.

| Chỉ số | Kết quả |
|---|---:|
| Frozen answer được đánh giá | 6 |
| Hai verifier cùng quyết định | 5/6 |
| Whole-answer chấp nhận | 1/6 |
| Claim-level chấp nhận | 0/6 |
| Whole chấp nhận nhưng claim từ chối | 1/6 |
| Claim chấp nhận nhưng whole từ chối | 0/6 |

Trường hợp bất đồng hỏi “What dataset is used?”. Gold answer là “ACL Anthology
Reference Corpus”, nhưng frozen answer trả `dataset-implicit`, `dataset-basic`,
`dataset-pn` và có Answer-F1/Evidence-F1 bằng 0. Whole-answer verifier chấp nhận
nhầm; claim-level verifier từ chối cả ba claim.

Năm frozen answer còn lại đều bị cả hai verifier từ chối. Hai trong số đó thuộc
natural-unanswerable và việc từ chối là phù hợp. Ba câu answerable còn lại cũng
có Answer-F1 rất thấp hoặc bằng 0, nên không có bằng chứng tự động cho thấy
claim-level đã từ chối một câu trả lời đúng trong pilot này.

## Diễn giải thận trọng

Pilot cho thấy claim-level có thể ngăn một unsafe acceptance mà whole-answer bỏ
lọt. Tuy nhiên claim-level chấp nhận 0/6, vì vậy cơ chế hiện tại quá bảo thủ để
khẳng định có utility tốt. Kết quả chỉ hỗ trợ kết luận: claim-level verification
đã chạy end-to-end, giải thích được claim bị loại và thể hiện trade-off an toàn –
khả năng trả lời.

Không dùng 0/6 như một metric cuối. Cần human review trên mẫu lớn hơn, đặc biệt
những frozen answer đúng nhưng có nhiều claim, để đo false rejection và hiệu
chỉnh prompt/threshold trên validation khác trước khi đánh giá cuối.
