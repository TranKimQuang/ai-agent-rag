# Result extraction pilot score

Reference này được tạo từ 15 context đã có người đọc và rà soát đề xuất AI:
7 context được đồng ý, 1 context được sửa, 6 context xác nhận không có kết quả
đầy đủ và 1 context mơ hồ được loại theo quy tắc bảo thủ. Người chấm đã nhìn thấy
đề xuất AI, vì vậy đây là **human-reviewed reference**, không phải independent
blind human gold. Prediction v2.3 được giữ nguyên khi chấm.

| Level | Precision | Recall | F1 | TP | Predicted | Gold |
|---|---:|---:|---:|---:|---:|---:|
| Exact tuple | 1.000 | 0.333 | 0.500 | 5 | 5 | 15 |
| Slot micro | 1.000 | 0.339 | 0.506 | 21 | 21 | 62 |

Precision tuyệt đối đi cùng recall thấp cho thấy validator hiện ưu tiên an toàn
và bỏ sót nhiều tuple hợp lệ. Mẫu chỉ có 15 context result-rich nên kết quả dùng
để đánh giá pilot, không đại diện cho toàn bộ QASPER.
