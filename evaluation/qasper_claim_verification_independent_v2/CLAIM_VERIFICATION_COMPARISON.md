# So sánh kiểm chứng whole-answer và claim-level trên tập QASPER độc lập

## Thiết kế

- Tập đánh giá được khóa trước khi chạy mô hình: 20 câu thuộc 20 paper, không trùng paper với các artifact đánh giá đã có.
- Phân bố: 4 câu boolean, 5 câu extractive, 5 câu abstractive và 6 câu được QASPER gắn nhãn unanswerable.
- Nguồn: AllenAI QASPER, revision `f3dbb74251046935841b0e3e184b8acac6e2d2a3`, SHA-256 `9af08092ee26c4f700202c1f90d1592b662926f23f3a308a10ff0a53345e37fe`.
- Không thay đổi ngưỡng hoặc chọn lại câu dựa trên kết quả của tập này.

## Kết quả end-to-end

| Chỉ số | Kết quả |
|---|---:|
| Câu hỏi | 20 |
| Câu answerable được trả lời | 4/14 |
| Câu unanswerable bị từ chối | 5/6 |
| Answer F1 toàn bộ | 0.261 |
| Evidence F1 toàn bộ | 0.300 |
| Thời gian trung bình | 8.75 giây |

Chỉ 5/20 câu đi tới bước so sánh verifier. Vì vậy, thí nghiệm end-to-end cho thấy retrieval và Evidence Gate vẫn là nút thắt trước verifier.

## So sánh verifier trên câu trả lời đã khóa

Để tách lỗi verifier khỏi lỗi retrieval, cùng 20 câu được chạy trong cấu hình kiểm soát: câu answerable dùng evidence chuẩn QASPER; câu unanswerable dùng distractor cùng paper. Câu trả lời được sinh một lần rồi giữ nguyên cho cả hai verifier.

| Chỉ số | Whole-answer | Claim-level runtime |
|---|---:|---:|
| Câu được kiểm tra | 18 | 18 |
| Chấp nhận | 3 | 11 |
| Thời gian trung bình | 5.78 giây | 9.87 giây |
| Thời gian trung vị | 5.20 giây | 0.00 giây |

Claim-level runtime dùng 14 claim qua fast path khớp nguyên văn, 1 claim qua NLI và 7 claim qua LLM. Hai verifier đồng ý ở 8/18 trường hợp.

Kết quả raw claim verifier (0/18 chấp nhận) chỉ là chẩn đoán. Nó không đại diện cho runtime vì bỏ qua fast path và NLI của ứng dụng.

## Kết quả chấm thủ công

Hai mươi câu đã được chấm riêng theo ba tiêu chí. Kết quả này không dùng để thay đổi ngưỡng hoặc chọn lại câu hỏi.

| Chỉ số | Số câu | Tỷ lệ |
|---|---:|---:|
| Câu trả lời đúng | 8/20 | 40,0% |
| Đúng hoặc thiếu một phần | 12/20 | 60,0% |
| Citation hỗ trợ trực tiếp | 8/20 | 40,0% |
| Citation hỗ trợ trực tiếp hoặc một phần | 13/20 | 65,0% |
| Quyết định trả lời/từ chối phù hợp | 15/20 | 75,0% |

Trong 14 câu answerable, tỷ lệ đúng nghiêm ngặt là 35,7%, citation hỗ trợ trực tiếp là 42,9% và quyết định trả lời/từ chối phù hợp là 85,7%. Trong 6 câu QASPER unanswerable, ba câu có evidence thực tế hỗ trợ một câu trả lời; điều này cho thấy nhãn unanswerable không thể được dùng một mình để kết luận hệ thống hallucinate.

Các nhóm lỗi chính gồm: sai cực tính ở câu boolean; trích sai thực thể hoặc số lượng; câu trả lời quá chung; retrieval không đưa đủ số liệu; và xung đột giữa nhãn QASPER với nội dung thực tế trong paper.

## Cách diễn giải

- “Verifier chấp nhận” chỉ cho biết citation hỗ trợ claim, không chứng minh câu trả lời đúng trọng tâm hoặc đầy đủ.
- Một số câu QASPER gắn nhãn unanswerable vẫn có đoạn văn cùng paper chứa câu trả lời trực tiếp. Vì vậy không thể coi mọi câu claim-level chấp nhận trong nhóm này là false positive.
- Claim-level giữ được nhiều claim khớp nguyên văn hơn whole-answer, nhưng cũng có thể giữ câu trả lời thiếu hoặc lệch trọng tâm như “Joint learning” hay “subtask 1/subtask 2”. Các guard kiểm tra đúng trọng tâm vẫn cần được đánh giá riêng.
- Bảng chấm con người tách ba tiêu chí: đúng nội dung, citation hỗ trợ và quyết định trả lời/từ chối. Không dùng Answer F1 thay cho ba tiêu chí này.

## Kết luận

Claim-level runtime có lợi về khả năng giữ lại claim được citation hỗ trợ và nhiều trường hợp được xử lý bằng fast path. Tuy nhiên, kết quả chấm thủ công cho thấy citation support không đồng nghĩa câu trả lời đúng hoặc đầy đủ. Nút thắt còn nằm ở retrieval, lựa chọn evidence và khả năng trả lời đúng trọng tâm. Tập 20 câu này được giữ nguyên như một phép đánh giá độc lập và không được dùng để tiếp tục tinh chỉnh hệ thống.
