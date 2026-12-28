# Pilot v3 — phân rã bằng Qwen3:4b

Chạy trên 5 câu đầu của nhóm development có ít nhất hai gold paragraph, kết nối Ollama local đã xác nhận. V2 là chẩn đoán fallback, v3 thực sự gọi model. Không dùng tập independent.

| Phương pháp | Recall@5 | MRR@5 | nDCG@5 | Full gold coverage |
|---|---:|---:|---:|---:|
| Hybrid + CE | 0.2900 | 0.3800 | 0.2530 | 0.00 |
| Selective reference (pool 20) | 0.3800 | 0.6400 | 0.4012 | 0.00 |
| Decomposition / Unconstrained / Constrained / No coverage | 0.2900 | 0.3800 | 0.2530 | 0.00 |

Qwen3 chạy thành công 5/5. Ba câu được phân thành hai điều kiện, hai câu được giữ nguyên. Hai câu có điều kiện gần như lặp lại cùng câu hỏi; không phải mọi câu có nhiều gold paragraph đều thực sự cần suy luận nhiều bước. Tất cả đối chứng set selection hòa CE về metrics trên mẫu này. Chưa có bằng chứng lợi ích, không thay đổi runtime. Thời gian tổng pilot 50,09 giây, gồm retrieval/CE/decomposition, không có answer generation.

Bước tiếp theo cần tách câu multi-hop thực sự và điều kiện không trùng nghĩa bằng rubric độc lập, kiểm tra bảng và provenance. Không tiếp tục chọn trọng số dựa trên mẫu 5 câu.
