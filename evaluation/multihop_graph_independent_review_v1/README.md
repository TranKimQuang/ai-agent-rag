# Phiếu đánh giá độc lập Multi-hop GraphRAG (55 câu)

Tập câu hỏi được chọn từ 55 paper QASPER khác nhau và không trùng ID paper đã xuất hiện trong các artifact nghiên cứu trước. Đây là danh sách ứng viên đã cố định, chưa có nhãn người đánh giá độc lập và chưa chạy mô hình.

| Nhóm | Câu |
|---|---:|
| Có từ hai đoạn evidence QASPER trở lên | 28 |
| Có evidence bảng/figure | 7 |
| Đơn giản | 10 |
| QASPER natural unanswerable | 10 |

## Cách kiểm tra

Mở independent_review.csv. Các cột đầu là câu hỏi, link paper, đáp án tham chiếu và đoạn nguồn QASPER, không có dự đoán của hệ thống. Người chấm điền:

- reviewed_answer: đáp án xác minh được từ paper.
- required_conditions: các điều kiện cần được đáp án thỏa mãn. Câu đơn giản chỉ cần một điều kiện.
- required_evidence_ids: ID các đoạn nguồn đủ để hỗ trợ từng điều kiện, hoặc mô tả trang/bảng nếu đoạn chưa được chuyển đổi.
- required_path: thực thể và quan hệ cần thiết trong trường hợp có suy luận qua nhiều bằng chứng. Nếu không cần đường đi, ghi không áp dụng.
- table_cells_checked: đối chiếu bảng gốc, số liệu theo hàng, cột, metric và đơn vị nếu có. Caption không được coi là dữ liệu của ô.
- review_status: approved / corrected / uncertain. Nếu chưa chắc, ghi lý do trong reviewer_notes.

Nếu nhãn unanswerable nhưng paper có bằng chứng, ghi nhận xung đột, không tự động coi trả lời là sai. Không chỉnh nhãn dựa trên kết quả hệ thống. Sau khi hoàn tất, lưu một bản CSV đã chấm riêng, tạo checksum mới trước khi dùng để đánh giá.
