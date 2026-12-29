# Prototype LLM local

Runtime mặc định của /ask định tuyến theo độ phức tạp: fast path trích xuất khi phù hợp, Qwen3:4b cho câu đơn giản và Qwen3:8b cho câu phức tạp. Claim-level verifier dùng cùng cơ chế định tuyến. Các model chạy qua Ollama local.
Ollama chỉ được gọi ở 127.0.0.1:11434; không dùng proxy hệ thống.

## Chuẩn bị

Cài Ollama từ https://ollama.com/download/windows rồi mở terminal mới:

```powershell
ollama pull qwen3:4b
ollama pull qwen3:8b
ollama list
```

Máy được kiểm tra có khoảng 16 GB RAM và GTX 1650 4 GB. Driver NVIDIA đã
được cập nhật từ 457.34 lên 617.14. Ollama nhận CUDA 13.4. Qwen3:8b lớn hơn
VRAM nên lần kiểm tra gần nhất chạy khoảng 39% trên GPU và 61% trên CPU;
mỗi câu có đáp án trong kiểm tra giao diện mất khoảng 69-87 giây. Lần gọi đầu
sau khi nạp model vẫn có thể chậm hơn đáng kể.
Không cài CUDA toolkit hoặc PostgreSQL cho bước này.

Qwen3:4b vẫn là cấu hình chạy nhanh hơn khi cần kiểm tra giao diện. Trong phép
so sánh cố định ngày 07/12/2026, 4B từ chối sai 3/3 câu có đáp án, còn 8B trả
lời đúng cả 3 câu với citation trực tiếp; cả hai đều từ chối đúng câu không có
bằng chứng. Đây là smoke test lịch sử, không phải kết quả 55 câu. Cấu hình mặc định hiện định tuyến 4B/8B. Trên máy hạn chế RAM, có thể đặt cả `OLLAMA_SIMPLE_MODEL` và `OLLAMA_MODEL` thành `qwen3:4b` trước khi chạy API.

## Smoke test độc lập

Tại thư mục ai-agent-rag:

```powershell
.\.venv\Scripts\python.exe -m scripts.smoke_local_llm
```

10 câu hỏi dùng evidence tổng hợp cố định; 7 có đáp án, 3 thiếu thông tin.
Đây chỉ kiểm tra phần sinh câu trả lời, không đo retrieval/QASPER.
Kết quả mới lưu results/local_llm_sentence_ids_<timestamp>.json, không ghi đè
kết quả thử ban đầu. Các cột chấm ngữ nghĩa để null
cho đến khi người đọc kiểm tra. Không coi quote hợp lệ là câu trả lời đúng.

## Chạy API với cấu hình mặc định

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Cấu hình mặc định tương đương:

```powershell
$env:ANSWER_BACKEND = 'ollama'
$env:OLLAMA_SIMPLE_MODEL = 'qwen3:4b'
$env:OLLAMA_MODEL = 'qwen3:8b'
$env:ANSWER_SUPPORT_CHECK = 'ollama_claim'
```

Verifier thường gọi mô hình local thêm một lần cho mỗi câu trả lời, giúp chặn nguồn
chỉ cùng chủ đề nhưng có thể làm tăng thời gian và từ chối một số câu chưa có
citation đủ rõ. Model được giữ trong bộ nhớ 30 phút giữa các lượt hỏi. Nếu toàn bộ
claim là chuỗi nguyên văn liên tiếp trong đúng sentence được trích dẫn, Agent dùng
kiểm tra xác định cho riêng claim đó và chỉ gửi các claim diễn giải hoặc ghép ý còn
lại sang verifier. Nếu mọi claim đều nguyên văn thì lượt LLM verifier thứ hai được
bỏ qua hoàn toàn. Với claim diễn giải Việt-Anh, Agent thử thêm mDeBERTa XNLI trên
CPU và chỉ bỏ qua verifier khi entailment đạt ít nhất 0,98; trường hợp chưa chắc vẫn
chuyển sang verifier Ollama được định tuyến theo intent (4B hoặc 8B). Câu hỏi lặp lại nguyên văn trên cùng tài liệu và cùng limit
được lấy từ cache trong RAM (tối đa 128 kết quả đã kiểm chứng); cache bị xóa khi
nạp tài liệu mới. Các model Hugging Face đã tải được ưu tiên mở từ cache local,
chỉ truy cập mạng nếu model thực sự chưa có. Muốn dùng chế độ trích xuất nhanh,
không gọi LLM:

```powershell
$env:ANSWER_BACKEND = 'extractive'
$env:ANSWER_SUPPORT_CHECK = 'off'
```

Dừng server cũ trước khi chạy cùng cổng. Nạp lại PDF nếu chỉ mục RAM đã mất.
POST /ask giữ nguyên request. Mỗi ý trả lời có số nguồn [1], [2]...
Metadata tên file/trang được lấy từ server, không tin metadata model tự viết.
Model chỉ chọn sentence_id từ các câu được server cấp; không tự chép quote.
Server tự lấy nguyên văn câu được chọn và metadata của chunk chứa câu đó.
Model từ chối: insufficient_evidence. ID sai/claim rỗng: HTTP 503 (lỗi output),
không giả thành thiếu bằng chứng. ID chỉ có hiệu lực trong request hiện tại.
Mất kết nối, JSON lỗi, timeout hoặc sinh dở: HTTP 503; không giả thành thiếu evidence.

Để quay về chế độ cũ, đặt ANSWER_BACKEND=extractive rồi khởi động lại server.

## Giới hạn

- Chỉ gửi tối đa 5 chunk, mỗi chunk 1800 ký tự; context 4096, output tối đa
  300 token cho cả generation và verifier.
- Kiểm tra ID hợp lệ không tự chứng minh claim được evidence hỗ trợ. Verifier
  tùy chọn có kiểm tra ngữ nghĩa nhưng chưa được đánh giá đủ để bật mặc định.
- Evidence gate vẫn là heuristic; câu hỏi liệt kê đã có kiểm tra directness nhưng
  chưa bao phủ mọi dạng câu hỏi. Confidence trong API không phải xác suất đúng.
- Prompt yêu cầu bỏ qua chỉ dẫn trong tài liệu không bảo đảm chống prompt injection.
- Đã chạy smoke model thật trên cả CPU và GPU; xem LOCAL_LLM_SMOKE_REPORT.md.
  Đây mới là phép thử nhỏ trên evidence tổng hợp, chưa phải đánh giá LLM trên
  QASPER và chưa đo peak RAM/VRAM.
- Không thay đổi hay chạy lại retrieval held-out để lựa chọn model.

## Cấu hình thực nghiệm bổ sung ngày 28/12/2026

`POST /experiments/multihop/ask` dùng `OLLAMA_SIMPLE_MODEL` (mặc định Qwen3:4b) cho phân rã, sinh câu trả lời, kiểm chứng claim và tổng hợp. Thực nghiệm đối chứng 55 câu thực thi Qwen3:4b cố định trên cả sáu mode, dùng cùng Hybrid-25 và tối đa năm chunk. Cấu hình này tách khỏi cơ chế 4B/8B của /ask.

Để chạy demo 4B-only do hạn chế phần cứng:

```powershell
$env:ANSWER_BACKEND = 'ollama'
$env:OLLAMA_SIMPLE_MODEL = 'qwen3:4b'
$env:OLLAMA_MODEL = 'qwen3:4b'
$env:ANSWER_SUPPORT_CHECK = 'ollama_claim'
.\.venv\Scripts\python.exe -m uvicorn app.main:app
```

Artifact: `evaluation/multihop_55_comparison_v1/manifest.json`, `answer_summary.json`. 55/55 câu hoàn thành, 120 lượt duy nhất, không lỗi thực thi; final test cũ giữ nguyên.
