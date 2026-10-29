# Thiết kế thực nghiệm cuối — Selective Ontology và Graph Retrieval

## Câu hỏi nghiên cứu

- RQ1: Selective Ontology có giảm các trường hợp Ontology làm xấu Hybrid mà vẫn
  giữ được các trường hợp được cứu vào Top-k không?
- RQ2: Structured graph retrieval có cải thiện truy hồi đối với nhóm câu hỏi
  Result-centric được xác định trước không?
- RQ3: Evidence path có giúp giải thích kết quả bằng các cạnh thực sự tồn tại
  trong Knowledge Graph và truy ngược được về PDF không?

## Baseline và ablation

### Nhóm câu hỏi tổng quát

1. Hybrid;
2. Hybrid + Ontology fixed-weight;
3. Hybrid + Selective Ontology.

### Nhóm Result-centric được gán trước khi chạy retrieval

1. Hybrid;
2. Graph-only;
3. Hybrid + Graph.

Không được lựa chọn câu hỏi Result-centric dựa trên kết quả sau khi chạy.
Tiêu chí chọn phải dựa trên nội dung câu hỏi như yêu cầu Method/Model, Dataset,
Metric hoặc Value.

```mermaid
flowchart LR
    Q[Câu hỏi] --> I{Result-centric?}
    I -->|Không| H[Hybrid / Selective Ontology]
    I -->|Có| E[Nhận diện entity và dimension]
    E --> R[Result node]
    R --> F[Method / Model / Dataset / Metric / Value]
    R --> C[Evidence Chunk]
    C --> P[Đoạn PDF + evidence path]
```

Prototype hiện có hai method độc lập:

- `result_graph`: chỉ sử dụng các Result path hợp lệ;
- `hybrid_result_graph`: hợp nhất danh sách Hybrid và Result graph bằng RRF.

Mỗi kết quả graph lưu `evidence_path`; từng cạnh được kiểm tra tồn tại trong RDF
graph trước khi trả về.

## Dữ liệu

- Development: thiết kế feature, debug và phân tích lỗi.
- Validation: chọn threshold `tau`, trọng số `lambda_fixed` và cấu hình graph.
- Final test: paper chưa dùng để tuning; giữ niêm phong đến khi cấu hình khóa.

Manifest của mỗi split phải lưu danh sách paper/question ID, hash file và commit.

## Metric retrieval

- Recall@5;
- MRR@5;
- nDCG@5;
- intervention rate;
- rescued / improved / worsened / lost at Top-5;
- coverage của concept linking và evidence path.

## Metric Answer Agent ở giai đoạn sau

- Answer-F1 hoặc correctness do người thật đánh giá;
- Evidence-F1;
- citation precision/recall;
- refusal accuracy trên natural unanswerable;
- thời gian xử lý;
- Cohen's Kappa giữa tối thiểu hai người đánh giá độc lập.

## Quy tắc khóa

1. Không tuning sau khi xem final test.
2. Chỉ một cấu hình cuối được chạy trên final test.
3. Lưu config, dataset hash, random seed, model/version và commit trước khi chạy.
4. Mọi thay đổi sau đó được ghi là nghiên cứu tiếp theo, không chạy lại để chọn
   điểm đẹp hơn.

## Sản phẩm cần có trước lần báo cáo tiếp theo

- sơ đồ Selective Ontology kèm công thức/pseudo-code;
- prototype Result-centric graph retrieval trả về evidence path thật;
- bảng thiết kế thực nghiệm theo các mục trên.
