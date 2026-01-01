# Hướng dẫn Cấu hình & So sánh Mô hình 📊

Tài liệu này cung cấp các đánh giá chi tiết về cấu hình, so sánh chất lượng và hiệu quả của các mô hình trong dự án Whisper API.

---

## 1. So sánh các Whisper Engine (Transcription)

Dự án hỗ trợ 3 engine chính:

| Engine | Tốc độ | Độ chính xác | VRAM (VGA) | Đặc điểm |
| :--- | :--- | :--- | :--- | :--- |
| **Faster-Whisper** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | Thấp | Sử dụng CTranslate2, ổn định nhất cho production. |
| **Insanely-Fast** | ⭐⭐⭐⭐⭐+ | ⭐⭐⭐⭐⭐ | Cao | Chạy dựa trên Transformers (Flash Attention), cực nhanh cho file dài. |
| **OpenAI Whisper** | ⭐⭐ | ⭐⭐⭐⭐⭐ | Trung bình | Engine gốc của OpenAI, tải mô hình lâu hơn. |

---

## 2. So sánh các kích thước Mô hình (Whisper Sizes)

| Size | Tốc độ | Độ chính xác | VRAM yêu cầu (FP16) |
| :--- | :--- | :--- | :--- |
| **Large-v2** | 🐢 Chậm | ⭐⭐⭐⭐⭐ | ~10 GB |
| **Large-v3** | 🐢 Rất chậm | ⭐⭐⭐⭐⭐+ | ~10 GB |

---

## 3. Bộ lọc Nhạc nền (UVR - Ultimate Vocal Remover)

Dự án sử dụng các mô hình MDX-NET để tách lời nói khỏi nhạc nền/tiếng ồn:

- **UVR-MDX-NET-Inst_HQ_5 (Mới)**:
    - **Ưu điểm**: Tách giọng nói (Vocals) sạch nhất, ít bị lẫn tiếng người vào nhạc nhất. Rất tốt cho việc lấy hội thoại.
    - **Nhược điểm**: Phần nhạc nền (Instrumental) có thể bị "muddy" (đục) hơn một chút so với HQ_4.
- **UVR-MDX-NET-Inst_HQ_4**: 
    - **Ưu điểm**: Tách nhạc nền cực sạch, âm thanh tách bạch, không bị đục. Tốc độ xử lý nhanh và ổn định.
    - **Nhược điểm**: Có thể còn sót lại một chút "vocal residue" (âm thanh giọng nói mờ) trong bản nhạc nền so với HQ_5.
---

## 4. Dịch thuật (Translation Engines)

Dự án tập trung vào các giải pháp dịch thuật chất lượng cao từ DeepL:

| Engine | Chất lượng | Chi phí | Đặc điểm |
| :--- | :--- | :--- | :--- |
| **DeepL Official** | ⭐⭐⭐⭐⭐ | Trả phí (API Key) | Ổn định tuyệt đối, tốc độ cao. |
| **DeepLX (Docker)** | ⭐⭐⭐⭐⭐ | Miễn phí | Cần tự cài Docker DeepLX. Hỗ trợ `DEEPLX_TOKEN` để bảo mật. |
| **PyDeepLX** | ⭐⭐⭐⭐ | Miễn phí | Sử dụng thư viện Python, không cần cài đặt server. |
| **DeepL-CLI** | ⭐⭐⭐⭐⭐ | Miễn phí | Sử dụng trình duyệt (Playwright), ổn định nhất khi bị chặn IP. |

> [!IMPORTANT]
> **Batching Strategy**: Dự án sử dụng cơ chế gộp câu thông minh. Đối với `DeepL-CLI`, các đoạn được gộp lên đến 1000 ký tự và xử lý trong cùng một phiên trình duyệt để tối ưu tốc độ và tránh bị khóa.

---

## 5. Các yếu tố quan trọng về Tài nguyên

1.  **VRAM (Video RAM)**: Nếu bạn bật đồng thời `is_separate_bgm` + `is_diarize` + `large-v3`, bạn cần ít nhất **12GB-16GB VRAM**.
2.  **VAD Filter**: Luôn bật `vad_filter=True` để bỏ qua các khoảng trống không có tiếng người, giúp giảm tải cho Whisper.
3.  **Compute Type**: 
    - `float16`: Tối ưu nhất cho GPU NVIDIA.
    - `int8_float16`: Tiết kiệm VRAM nhưng vẫn giữ được tốc độ.
4.  **Diarization**: Yêu cầu `HF_TOKEN` và lần chạy đầu tiên sẽ tự động tải các mô hình của Pyannote (~2GB).

---

## 💡 Khuyến nghị cấu hình (Best Practices)

- **"Tiêu chuẩn"**: `faster-whisper` + `large-v3` + `float16` + `VAD=True`.
- **"PC Yếu"**: `faster-whisper` + `small` + `float16` + `VAD=True`.
- **"Sản xuất Video chuyên nghiệp"**: `UVR_HQ4` + `faster-whisper` + `large-v3` + `DeepL`.
