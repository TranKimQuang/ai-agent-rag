# Pilot v1 — Multi-hop evidence selection (development)

20 câu đầu tiên theo thứ tự gốc development v10, cùng candidate pool Hybrid25 cho baseline cross-encoder và đối chứng graph. Selective reference dùng pool native 20 như runtime hiện tại. Tất cả trả về tối đa 5 chunk, không sinh câu trả lời. Kết quả không áp dụng cho final test.

| Phương pháp | Recall@5 | MRR@5 | nDCG@5 | Full gold coverage |
|---|---:|---:|---:|---:|
| Hybrid + CE | 0.5725 | 0.3150 | 0.3516 | 0.50 |
| Selective reference (pool 20) | 0.6450 | 0.3717 | 0.3951 | 0.55 |
| Decomposition, no graph | 0.4725 | 0.2842 | 0.3041 | 0.40 |
| Unconstrained graph | 0.4625 | 0.2650 | 0.2897 | 0.40 |
| Ontology-constrained graph | 0.4625 | 0.2675 | 0.2919 | 0.40 |
| Constrained without coverage | 0.4625 | 0.2675 | 0.2919 | 0.40 |

19/20 câu có một condition theo bộ phân rã rule; chỉ 1 câu có 2 condition. 19/20 gold sets nằm toàn bộ trong pool. 42 chunk được chọn có đường dẫn constrained, trong đó 24 đường có mọi nguồn cạnh nằm trong top-5 đã chọn. Coverage thay đổi thứ tự một câu, chưa giúp chất lượng. Đây là dấu hiệu cần phân rã tốt hơn, tránh can thiệp vào câu đơn giản và yêu cầu provenance của đường dẫn phải có trong tập chọn. Chưa đủ mẫu multi-hop để kết luận phương pháp.

Chạy lại trong thư mục khác bằng `python -m scripts.benchmark_multihop_graph --limit 20 --legacy-pilot --output <new_directory>`. Giữ kết quả gốc trong results.json.
