# Phân tích các trường hợp Selective Ontology không kích hoạt

> Thống kê hậu nghiệm từ artifact final đã lưu; không chạy lại retrieval và
> không dùng để thay đổi threshold hay cấu hình.

- Tổng số câu không kích hoạt: **26**
- Threshold đã khóa: **0.85**
- Confidence dưới 0,5: **24/26**
- Confidence từ 0,5 đến dưới threshold: **2/26**

## Nguyên nhân chính, phân loại loại trừ nhau

| Nguyên nhân | Số câu |
|---|---:|
| Không có query concept đủ tin cậy | 22 |
| Có concept nhưng không có quan hệ hỗ trợ với chunk | 2 |
| Có quan hệ nhưng semantic link yếu hoặc mơ hồ | 2 |
| Confidence tổng hợp vẫn dưới threshold | 0 |

## Feature bằng 0, có thể chồng lấp

| Feature | Số câu bằng 0 |
|---|---:|
| `link_confidence` | 22 |
| `ambiguity_margin` | 22 |
| `source_reliability` | 22 |
| `specificity` | 0 |
| `relation_strength` | 24 |
| `result_context` | 25 |

## Chi tiết 26 câu

| Câu hỏi | Confidence | Lý do chính | Link | Margin | Relation | Result |
|---|---:|---|---:|---:|---:|---:|
| what sentiment sources do they compare with? | 0.6813 | `ambiguous_or_weak_semantic_link` | 0.714 | 0.364 | 1.000 | 0.000 |
| How they prove that multi-head self-attention is at least as powerful as convolution layer? | 0.6160 | `ambiguous_or_weak_semantic_link` | 0.611 | 0.135 | 1.000 | 0.000 |
| Do they impose any grammatical constraints over the generated output? | 0.4273 | `no_relation_support` | 0.559 | 0.020 | 0.000 | 0.000 |
| How do they handle polysemous words in their entity library? | 0.4172 | `no_relation_support` | 0.572 | 0.048 | 0.000 | 0.000 |
| Do they repot results only on English data? | 0.2050 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.550 |
| What numerical experiments they perform? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| Does the dataset contain non-English reviews? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| How is correctness of automatic derivation proved? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| What is the metric that is measures in this paper? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| How much improvement is gained from the proposed approaches? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| Is infinite-length sequence generation a result of training with maximum likelihood? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| What kind of settings do the utterances come from? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| How is performance measured? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| What large corpus is used for experiments? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| what were the baselines? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| What datasets are used for experiments on three other tasks? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| What were the variables in the ablation study? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| how many speeches are in the dataset? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| How is morphology knowledge implemented in the method? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| What is barycentric Newton diagram? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| Why did they think this was a good idea? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| How big is dataset used for fine-tuning model for detection of red flag medical symptoms in individual statements? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| Is there any explanation why some choice of language pair is better than the other? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| How is the data in RAFAEL labelled? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| What is their baseline model? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |
| What is the size of the dataset? | 0.1500 | `no_query_link` | 0.000 | 0.000 | 0.000 | 0.000 |

## Kết luận

Nút thắt chính là coverage của query concept và quan hệ tri thức. Việc hạ
threshold không được đề xuất vì sẽ mở gate cho các liên kết semantic yếu hoặc
mơ hồ; hướng phù hợp là cải thiện chất lượng liên kết và Result Graph trên dữ
liệu độc lập.
