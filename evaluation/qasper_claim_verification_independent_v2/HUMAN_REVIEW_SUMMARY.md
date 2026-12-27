# Kết quả chấm thủ công trên tập QASPER độc lập

## Phạm vi

- 20 câu thuộc 20 paper, được khóa trước khi chạy mô hình.
- Ba tiêu chí được chấm riêng: đúng nội dung, citation hỗ trợ và quyết định trả lời/từ chối.
- Không dùng tập này để điều chỉnh ngưỡng hoặc chọn lại câu hỏi.

## Kết quả chính

| Chỉ số | Số câu | Tỷ lệ |
|---|---:|---:|
| Câu trả lời đúng | 8/20 | 40.0% |
| Đúng hoặc thiếu một phần | 12/20 | 60.0% |
| Citation hỗ trợ trực tiếp | 8/20 | 40.0% |
| Citation hỗ trợ trực tiếp hoặc một phần | 13/20 | 65.0% |
| Quyết định trả lời/từ chối phù hợp | 15/20 | 75.0% |

## Theo loại câu

| Nhóm | Đúng nội dung | Citation trực tiếp | Quyết định phù hợp |
|---|---:|---:|---:|
| Answerable (14) | 35.7% | 42.9% | 85.7% |
| QASPER unanswerable (6) | 50.0% | 33.3% | 50.0% |

## Nhóm lỗi đại diện

- Sai cực tính boolean: câu 1 và 2.
- Trích sai thực thể hoặc đếm sai: câu 9 và 12.
- Câu trả lời quá chung hoặc thiếu nội dung: câu 5, 10, 14 và 17.
- Retrieval không đưa đủ số liệu nhưng hệ thống từ chối hợp lý: câu 11 và 13.
- Nhãn QASPER unanswerable xung đột với evidence thực tế: câu 15, 18 và 20.
- Câu hỏi/định nghĩa còn mơ hồ: câu 16 và 19.

## Kết luận

Kết quả cho thấy nút thắt không chỉ nằm ở verifier. Lỗi còn đến từ retrieval thiếu evidence, trích sai thực thể hoặc số lượng và câu trả lời quá chung. Claim-level verifier giúp kiểm tra citation theo từng claim, nhưng không tự bảo đảm câu trả lời đúng trọng tâm. Vì vậy báo cáo cần trình bày riêng ba tiêu chí trên và không tuyên bố verifier đã giải quyết toàn bộ chất lượng Answer Agent.
