# Result extraction validation comparison

## Protocol

- The 15 frozen result-rich contexts and 18 AI-assisted reference tuples were unchanged.
- All metrics below use the same `manual_gold_ai_assisted.csv`.
- These are development diagnostics, not independent human evaluation.
- v2.2 and v2.3 replayed the same 37 frozen Qwen candidates without another LLM call.

## Results

| Run | Change | Predicted | TP | Precision | Recall | Exact F1 | Slot F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| v2.1 | Strict single-span validation | 2 | 2 | 1.000 | 0.111 | 0.200 | 0.195 |
| v2.2 | Evidence expansion up to three sentences | 5 | 3 | 0.600 | 0.167 | 0.261 | 0.379 |
| v2.3 | Evidence expansion + conservative role normalization | 5 | 5 | 1.000 | 0.278 | 0.435 | 0.442 |
| v3 prompt | New multi-sentence prompt, Qwen3:4b rerun | 2 | 2 | 1.000 | 0.111 | 0.200 | 0.195 |

## Decision

Use v2.3 as the current development implementation. It improves exact F1 from
0.200 to 0.435 while preserving precision at 1.000 on the AI-assisted reference.
The v3 prompt-only rerun is retained as a negative result: additional prompting
did not fix entity-role assignment for named systems such as SENNA, PTK, and
`CK_1`.

The remaining bottleneck is candidate generation and entity-role linking, not
SHACL or exact-evidence validation. Do not add more case-specific rules based on
this 15-context pilot before independent human review; doing so would risk
overfitting the development sample.

## Human-reviewed reference

Một người đã rà soát đủ 15 context trong phiếu có hiển thị đề xuất AI. Sau khi
chuẩn hóa nhãn, reference có 15 tuple: 7 context đồng ý, 1 context sửa, 6 context
không có tuple đầy đủ và 1 context mơ hồ được loại theo quy tắc bảo thủ. Với
reference này, v2.3 đạt exact-tuple precision `1.000`, recall `0.333`, F1 `0.500`;
slot-micro precision `1.000`, recall `0.339`, F1 `0.506`.

Đây là human review của đề xuất AI, không phải blind independent human gold. Nó
thay thế metric AI-assisted khi mô tả pilot có người kiểm tra, nhưng không được
dùng để tuyên bố độ chính xác trên một benchmark đại diện.

## Safety checks retained

- Results explicitly attributed to cited prior work remain rejected.
- Numeric dataset sizes remain invalid dataset names.
- Generic entities such as `these models` cannot identify a method/model.
- Threshold and subjectivity-level values cannot be accepted as accuracy.
- Every accepted tuple still requires an exact contiguous evidence span and
  passes SHACL.
