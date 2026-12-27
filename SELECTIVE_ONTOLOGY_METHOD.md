# Selective Ontology-aware Retrieval

## 1. Giả thuyết nghiên cứu

Ontology chỉ nên tác động lên thứ hạng khi câu hỏi được liên kết với concept đủ
tin cậy và ứng viên truy hồi có quan hệ tri thức đủ cụ thể. Khi bằng chứng này
yếu, hệ thống phải giữ nguyên thứ hạng Hybrid để hạn chế query drift và
re-ranking sai.

## 2. Tín hiệu của ontology gate

Với câu hỏi `q` và tập ứng viên Hybrid `D`, hệ thống tính sáu feature trong
khoảng `[0, 1]`:

- `L(q)`: confidence của concept link tốt nhất;
- `M(q)`: khoảng cách giữa ứng viên concept tốt nhất và thứ hai. Với một exact
  alias duy nhất, giá trị bằng `1`; với một semantic link duy nhất, khoảng cách
  tới ngưỡng linking được chuẩn hóa;
- `S(q)`: độ tin cậy theo nguồn linking, bằng `1` cho exact alias và `0.75` cho
  semantic link;
- `P(q)`: độ đặc hiệu của concept, giảm đối với graph hub có nhiều hàng xóm;
- `R(q,D)`: quan hệ concept mạnh nhất giữa câu hỏi và các chunk ứng viên;
- `C(q,D)`: Result-context tốt nhất, dựa trên cấu trúc
  Method/Model–Dataset–Metric–Value–Evidence Chunk.

```mermaid
flowchart LR
    Q[Câu hỏi] --> H[Hybrid BM25 + Semantic + RRF]
    Q --> L[Concept linking]
    H --> D[Candidate pool]
    L --> G[Ontology confidence gate]
    D --> G
    G -->|confidence < tau| K[Giữ nguyên Hybrid; lambda = 0]
    G -->|confidence >= tau| O[Ontology re-ranking; lambda = lambda fixed]
    K --> T[Top-k + score breakdown]
    O --> T
```

## 3. Công thức

Ontology confidence được định nghĩa trước khi chạy final test:

```text
G(q,D) = 0.30 L(q)
       + 0.15 M(q)
       + 0.15 S(q)
       + 0.15 P(q)
       + 0.15 R(q,D)
       + 0.10 C(q,D)
```

Với threshold `tau` được chọn trên validation:

```text
lambda(q) = lambda_fixed, nếu G(q,D) >= tau
lambda(q) = 0,            nếu G(q,D) < tau

score(d|q) = normalized_RRF(d|q) * (1 + lambda(q) * ontology_score(d|q))
```

Giá trị thử ban đầu là `tau=0.70`. Cấu hình cuối đã khóa trên validation là
`tau=0.85`, `lambda_fixed=0.05`, giữ nguyên trên final test ngày 04/11/2026.
Đây cũng là cấu hình mặc định của runtime. Xem kết quả final và phân tích
hậu nghiệm trong `evaluation/qasper_selective_protocol_v1/`.

## 4. Pseudo-code

```text
function selective_ontology_retrieve(question, k):
    candidates = hybrid_retrieve(question, candidate_pool)
    links = link_question_to_concepts(question)
    ontology_matches = score_ontology(question, candidates)

    features = build_gate_features(links, ontology_matches)
    confidence = weighted_sum(features)

    if confidence < locked_threshold:
        lambda = 0
    else:
        lambda = locked_ontology_weight

    for candidate in candidates:
        candidate.score = normalize_rrf(candidate.score)
                        * (1 + lambda * candidate.ontology_score)

    return top_k(candidates)
```

## 5. Thông tin kiểm chứng trả về

Mỗi kết quả của `hybrid_selective_ontology` lưu:

- `ontology_confidence`;
- `ontology_gate_applied`;
- `effective_ontology_weight`;
- sáu `ontology_gate_features`;
- `ontology_score` và giải thích quyết định gate.

Nhờ vậy có thể kiểm tra lại từng quyết định thay vì chỉ ghi một câu giải thích
chung chung.

## 6. Ablation và chỉ số

Ba cấu hình bắt buộc:

1. Hybrid;
2. Hybrid + Ontology với trọng số cố định;
3. Hybrid + Selective Ontology.

Ngoài Recall@5, MRR@5 và nDCG@5, báo cáo thêm:

- intervention rate;
- số câu được cứu vào Top-5;
- số câu cải thiện thứ hạng trong Top-5;
- số câu bị làm xấu trong Top-5;
- số câu bị mất khỏi Top-5;
- số câu không đổi hoặc cả hai phương pháp đều bỏ lỡ.

`scripts/run_benchmark.py` đã xuất các số này vào
`selective_ontology_interventions.json`.

## 7. Protocol chống rò rỉ test

1. Chốt feature và công thức trên development.
2. Chọn duy nhất threshold và trọng số trên validation.
3. Lưu cấu hình, hash dataset và commit vào manifest khóa.
4. Không mở hoặc chạy final test trong các bước trên.
5. Chạy final test đúng một lần sau khi cả Selective Ontology và structured
   graph retrieval đã được khóa.


## 8. Trạng thái khóa kỹ thuật

Mốc 27/12/2026 giữ threshold gate 0,85 và trọng số 0,05 theo cấu hình final đã khóa. Các thử nghiệm candidate retrieval, discourse, cross-encoder và query-to-fact sau final được lưu với kết quả riêng. Chưa có bằng chứng đủ mạnh trên tập độc lập để thay thế phương pháp chính. Xem `FINAL_EXPERIMENT_SUMMARY.md` mục 11–14.
