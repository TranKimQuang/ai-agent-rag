# Pilot v2 — Chẩn đoán nhiều gold evidence

8 câu đầu có từ hai gold paragraph trên development v10. Cấu hình yêu cầu các nguồn cạnh graph đều nằm trong pool 25 và trong tập chọn mới cộng điểm graph. Câu một điều kiện fallback về Hybrid + CE.

| Phương pháp | Recall@5 | MRR@5 | nDCG@5 | Full gold coverage |
|---|---:|---:|---:|---:|
| Hybrid + CE | 0.3896 | 0.3667 | 0.2907 | 0.000 |
| Selective reference (pool 20) | 0.4875 | 0.7125 | 0.5007 | 0.125 |
| Các cấu hình decomposition / graph / ablation | 0.3896 | 0.3667 | 0.2907 | 0.000 |

Cả 8 câu đều rơi vào rule_fallback khi gọi local LLM từ tiến trình bị giới hạn kết nối. Do đó v2 không đánh giá được phân rã bằng LLM; giữ artifact để ghi nhận lỗi thực thi. 7/8 câu có một condition, chỉ 1 câu có hai. Tiếp tục pilot với kết nối local đã xác nhận và log nguyên nhân fallback, không dùng tập independent.
