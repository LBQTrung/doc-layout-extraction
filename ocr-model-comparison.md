# OCR / Document-VLM model comparison

Đánh giá 12 model OCR (RapidOCR baseline + 11 model được yêu cầu/tìm thêm) cho pipeline
trích xuất layout tài liệu. Gồm 2 phần: **đo trực tiếp** (chạy thật trên máy, cùng
ground truth) và **literature** (báo cáo số liệu đã verify từ nguồn chính thức, không
chạy tay do giới hạn thời gian/tài nguyên).

## Phương pháp đo trực tiếp

- **Máy**: MacBook M4 Pro, 24GB RAM, MPS/Metal (không có GPU NVIDIA/CUDA).
- **Ground truth**: 188 fact gắn nhãn tay trên 4 ảnh scan thật (`tests/images/test_1..4.jpg`),
  y hệt bộ dùng để đo RapidOCR baseline trong `tests/code/test_extraction_quality.py`.
- **Tiền xử lý**: cả 4 ảnh được chạy qua `step_2_normalization.process_document_photo`
  (deskew + relight, không dewarp) một lần, dùng chung cho mọi model — đảm bảo so sánh công bằng.
- **Chấm điểm**: chuẩn hoá text đầu ra (bỏ khoảng trắng, viết hoa) rồi kiểm tra từng
  keyword có xuất hiện dạng substring hay không — **giống hệt logic** của bài test RapidOCR gốc.
- **Môi trường**: venv cô lập riêng cho từng công cụ (không đụng vào venv chính của dự án).

## 1. Kết quả đo trực tiếp (đã chạy thật)

| Model | Tham số | Điểm (188 fact) | Thời gian (4 ảnh) | Tiếng Việt | Ghi chú |
|---|---|---|---|---|---|
| **Surya OCR 2** | ~650-686M | **97.9% (184/188)** | 426s | ✅ có (73.2% pass rate, tài liệu chính thức) | Cao nhất, nhưng chậm nhất trong nhóm đo được. Chạy qua llama.cpp/Metal. |
| **PaddleOCR classic (PP-OCRv5 + rec `latin`)** | ~5M | **97.3% (183/188)** | **61s** | ✅ có (model `latin` chính thức hỗ trợ) | Vượt cả RapidOCR baseline, nhẹ và nhanh nhất trong mọi model test tay. CPU-only. |
| RapidOCR (baseline hiện tại) | — | 95.2% (179/188) | — | dùng lang=`latin` cho VN theo comment sẵn có | Baseline đang dùng trong `step-3-text-layout-extraction.py`. |
| GLM-OCR (MLX) | 0.9B | 93.6% (176/188) | 578s | ❌ không (chỉ 8 ngôn ngữ cố định, không có VN) | Docling preset `GLMOCR_MLX`, chạy ổn trên Apple Silicon. |
| Granite-Docling (MLX) | 258M | 68.6% (129/188) | 201s | ❌ không (chỉ EN + JA/AR/ZH thử nghiệm) | Docling preset `GRANITEDOCLING_MLX`. Yếu trên ảnh scan nhiễu/mờ. |
| DeepSeek-OCR (Ollama, GGUF) | ~3.3B | 26.1% (49/188)* | 66s | ⚠️ chưa xác nhận | *Nghi ngờ do prompt mặc định của docling hoặc mất chất lượng khi quantize GGUF — không đại diện đúng khả năng thật của model (xem ghi chú bên dưới). |
| Qwen2.5-VL-3B (MLX) | 3B | **LỖI tích hợp (0%)** | 996s | claim có (chưa tự verify được) | Cảnh báo `processor.__call__` kwargs — lỗi tương thích phiên bản docling/mlx-vlm, không phản ánh chất lượng model. Không tính vào xếp hạng. |

**Về DeepSeek-OCR và Qwen2.5-VL-3B**: cả hai đều bị vấn đề tích hợp/harness (không phải giới hạn model). DeepSeek-OCR chạy qua Ollama dùng prompt mặc định của docling (`<|grounding|>Convert the document to markdown.`) và bản quantize GGUF F16 — kết quả kém hơn nhiều so với con số 75.7 olmOCR-Bench đã verify trong literature, nên khả năng cao là vấn đề cấu hình chứ không phải model kém. Qwen2.5-VL-3B lỗi hoàn toàn ở tầng processor, cần fix riêng mới đo được — không nên dùng số 0% để đánh giá model này.

## 2. Kết quả literature (đã verify qua nguồn chính thức, chưa chạy tay)

| Model | Tham số | Benchmark verified | License | Tiếng Việt | Vì sao không test tay |
|---|---|---|---|---|---|
| **PaddleOCR-VL-1.6** | 0.9B | 96.33 OmniDocBench v1.6 — *tự công bố, chưa có trong leaderboard chính thức của OmniDocBench* | Apache 2.0 | ✅ có, nêu tên rõ ràng | Không phải docling preset, cần setup MLX-VLM riêng theo tutorial chính thức (đã verify trên **Apple M4** — đúng chip máy bạn). Ưu tiên cao nếu cần test thêm. |
| **MinerU2.5-Pro** | 1.2B | 95.69–95.75 OmniDocBench v1.6 (verified trong leaderboard gốc) | Apache 2.0 (weights) | ⚠️ chưa xác nhận cho nhánh VLM | Cần cài `mineru[mlx]` riêng, không phải docling preset. |
| **dots.ocr** | 1.7B (decoder) / ~3B (tổng) | 79.1 olmOCR-Bench (verified) | MIT | ⚠️ chưa xác nhận | Không official trên Mac, cộng đồng xác nhận chạy được nhưng **rất chậm** (vài phút/trang). |
| **olmOCR-2-7B** | ~8B | 82.4 olmOCR-Bench (verified, có 0.1 điểm lệch nội bộ giữa 2 nguồn của chính AI2) | Apache 2.0 | ❌ không — chỉ tiếng Anh, nêu rõ trong paper | Không liên quan use case tiếng Việt; không có hỗ trợ Mac chính thức. |
| **SmolDocling** | 256M | Không có điểm OmniDocBench verify được — chỉ có benchmark nội bộ (`docling-eval`) | CDLA-Permissive-2.0 (không phải Apache 2.0 như phần mô tả ghi nhầm) | ❌ không | Là bản tiền nhiệm của Granite-Docling — đã có benchmark trực tiếp (GitHub issue docling-project/docling#3202) cho thấy chậm hơn 2.5x và kém chính xác hơn Granite-Docling. Bỏ qua vì dư thừa. |

## 3. Về con số bạn dán ban đầu

Vài số liệu trong prompt gốc **không khớp nguồn chính thức** (văn bản có dấu hiệu bị xáo trộn khi scrape, ví dụ tag rác "MediumSpheron", "#site_title"):

- **DeepSeek-OCR "75.4"**: sai — đây thực ra là điểm của **Nanonets-OCR2-3B** (model khác) trên cùng bảng olmOCR-Bench của AllenAI. Số đúng của DeepSeek-OCR là **75.7**.
- **PaddleOCR-VL-1.6 "96.33 vượt MinerU2.5-Pro 95.69"**: hai con số có thật (mỗi bên tự công bố) nhưng **không phải so sánh cùng lần chấm độc lập** — bản thân OmniDocBench chưa liệt kê PaddleOCR-VL-1.6 trong leaderboard của họ.
- **dots.ocr "~1.7B" vs "3B"**: không mâu thuẫn — 1.7B là riêng phần decoder, ~3B là tổng cả vision encoder.
- **GLM-OCR**: số liệu bạn nêu chủ yếu đúng (0.9B, 8 ngôn ngữ, VRAM thấp); riêng con số benchmark "olmOCR-bench 75.2" không tìm thấy trong paper gốc — không dùng số này.

## Khuyến nghị

Cho use case tài liệu tiếng Việt (hóa đơn, có dấu):

1. **PaddleOCR classic (rec model `latin`)** là lựa chọn thực dụng nhất: 97.3%, 61 giây cho 4 ảnh, chỉ ~5M tham số, CPU-only, Apache 2.0, và đã xác nhận hỗ trợ tiếng Việt. Đây cũng là họ model gốc mà RapidOCR baseline hiện tại đang dùng lại (RapidOCR = ONNX repack của PP-OCR), nên việc "nâng cấp" gần như không tốn thêm chi phí vận hành.
2. **Surya OCR 2** cho độ chính xác cao nhất (97.9%) nếu chấp nhận đánh đổi ~7x thời gian xử lý — đáng cân nhắc nếu throughput không phải ưu tiên số 1.
3. **PaddleOCR-VL-1.6** là ứng viên literature đáng test tay tiếp theo nếu muốn thử hướng VLM — có tutorial chính thức verify trên đúng chip M4, và Vietnamese support rõ ràng nhất trong nhóm VLM.
4. Không khuyến nghị Granite-Docling, GLM-OCR, DeepSeek-OCR (qua Ollama), Qwen2.5-VL-3B (MLX), olmOCR, SmolDocling cho use case này — do thiếu hỗ trợ tiếng Việt, điểm thấp, hoặc lỗi tích hợp chưa khắc phục.
