# Human evaluation và phân xử QASPER Answer Agent

Ngày tổng hợp: 01/12/2026

## Phạm vi

Kết quả này tổng hợp 30 câu đã được hai người chấm theo cùng rubric:

- 20 câu answerable;
- 10 câu natural unanswerable;
- hai nhãn cho mỗi câu: mức hỗ trợ của citation và tính hợp lý của quyết định
  trả lời/từ chối.

Hai phiếu chấm gốc được giữ nguyên. Bảy bất đồng được phân xử riêng trong
`human_evaluation_labels_30.csv` và Google Sheet tổng hợp.

## Mức đồng thuận

| Tập | Citation trùng | κ citation | Quyết định trùng | κ quyết định |
|---|---:|---:|---:|---:|
| Answerable, 20 câu | 14/20 (70,0%) | 0,597 | 20/20 (100%) | 1,000 |
| Natural unanswerable, 10 câu | 9/10 (90,0%) | 0,808 | 9/10 (90,0%) | 0,000 |
| Gộp, 30 câu | 23/30 (76,7%) | 0,662 | 29/30 (96,7%) | 0,927 |

κ quyết định của nhóm natural unanswerable bằng 0 dù tỷ lệ trùng là 90% vì
người chấm 2 dùng cùng một nhãn cho cả 10 câu. Đây là prevalence paradox; do đó
phải báo cáo κ cùng tỷ lệ đồng thuận thô.

## Kết quả sau phân xử

| Chỉ số | Kết quả |
|---|---:|
| Answerable: quyết định được chấm Đúng | 10/20 (50,0%) |
| Natural unanswerable: từ chối theo nhãn QASPER | 6/10 (60,0%) |
| Natural unanswerable: quyết định được người chấm chấp nhận | 10/10 (100%) |
| Citation hỗ trợ trực tiếp trong các câu đã trả lời | 11/18 (61,1%) |
| Citation hỗ trợ một phần | 2/18 (11,1%) |
| Citation không hỗ trợ | 5/18 (27,8%) |
| Citation có ích, trực tiếp hoặc một phần | 13/18 (72,2%) |
| Quyết định trả lời/từ chối được chấm Đúng | 20/30 (66,7%) |

Bốn câu natural unanswerable được hệ thống trả lời thay vì từ chối. Citation của
cả bốn câu vẫn hỗ trợ nội dung trả lời sau phân xử. Điều này cho thấy “không có
evidence chuẩn” trong QASPER không đồng nghĩa mọi evidence do hệ thống tìm được
đều không hỗ trợ; gold evidence có thể chưa đầy đủ.

## Bảy trường hợp phân xử

Các câu 7, 14, 24, 25, 30, 31 và 41 có ít nhất một nhãn khác nhau. Nhãn cuối:

| STT | Citation cuối | Quyết định cuối | Ghi chú ngắn |
|---:|---|---|---|
| 7 | Hỗ trợ trực tiếp | Đúng | Citation nêu trực tiếp so sánh với baseline/mô hình khía cạnh. |
| 14 | Không hỗ trợ | Đúng | Citation nói chiều phoneme→grapheme, không chứng minh chiều được hỏi. |
| 24 | Không hỗ trợ | Đúng | Có giới thiệu ARM nhưng chưa chứng minh dùng pretrained model trong parser. |
| 25 | Hỗ trợ một phần | Đúng | Chỉ xác nhận một phần pipeline/đặc trưng. |
| 30 | Không hỗ trợ | Sai | Citation/runtime và câu trả lời không nhất quán với gold. |
| 31 | Không hỗ trợ | Sai | Citation chưa đủ kết luận các attention head có cùng đầu ra. |
| 41 | Hỗ trợ trực tiếp | Đúng | Có evidence cho supervised/semi-supervised; câu trả lời chưa nêu Binary/CRF. |

## Giới hạn phương pháp

Người chấm 2 được giải thích rubric và thuật ngữ. Nếu hai người đã trao đổi nhãn
cụ thể, kết quả phải được trình bày là **human review có hướng dẫn**, không phải
hai lượt annotation hoàn toàn độc lập. Mẫu 30 câu vẫn là pilot human evaluation,
không thay thế một nghiên cứu người dùng quy mô lớn.

## Artifact

- `human_evaluation_labels_30.csv`: nhãn gốc và nhãn cuối của 30 câu.
- `human_evaluation_summary.json`: chỉ số đồng thuận và kết quả sau phân xử.
- Google Sheet tổng hợp:
  <https://docs.google.com/spreadsheets/d/1IIpruMqABmnUo9W1kj1x7k1vsfeKthfhJ1MDotRXYEE/edit>
