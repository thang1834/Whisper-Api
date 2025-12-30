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
| **Tiny** | ⚡ Siêu nhanh | ⭐ (Nhiều lỗi) | ~1 GB |
| **Base** | ⚡ Nhanh | ⭐⭐ | ~1 GB |
| **Small** | ✅ Khá | ⭐⭐⭐ | ~2 GB |
| **Medium** | 🐢 Chậm | ⭐⭐⭐⭐ | ~5 GB |
| **Large-v3** | 🐢 Rất chậm | ⭐⭐⭐⭐⭐+ | ~10 GB |

---

## 3. Bộ lọc Nhạc nền (UVR - Ultimate Vocal Remover)

Dự án sử dụng các mô hình MDX-NET để tách lời nói khỏi nhạc nền/tiếng ồn:

- **UVR-MDX-NET-Inst_HQ_4**: 
    - **Ưu điểm**: Tách lời sạch nhất, chất lượng phòng thu. Khuyên dùng cho Audio nhiều nhạc.
    - **Nhược điểm**: Chạy rất nặng, tốn nhiều VRAM.
- **UVR-MDX-NET-Inst_3**: 
    - **Ưu điểm**: Nhanh, nhẹ hơn.
    - **Nhược điểm**: Có thể còn sót lại tạp âm ở mức độ thấp.

---

## 4. Dịch thuật (Translation Engines)

Dự án tập trung vào các giải pháp dịch thuật chất lượng cao từ DeepL:

| Engine | Chất lượng | Chi phí | Đặc điểm |
| :--- | :--- | :--- | :--- |
| **DeepL Official** | ⭐⭐⭐⭐⭐ | Trả phí (API Key) | Ổn định tuyệt đối, tốc độ cao. |
| **DeepLX (Docker)** | ⭐⭐⭐⭐⭐ | Miễn phí | Cần tự cài Docker DeepLX. Phù hợp cho cá nhân. |
| **PyDeepLX** | ⭐⭐⭐⭐ | Miễn phí | Không cần cài đặt server, sử dụng trực tiếp API web của DeepL. |

> [!IMPORTANT]
> **Batching Strategy**: Dự án tự động gộp nhiều câu vào một "Chunk" lớn (lên tới 4500 ký tự) để tối ưu hóa tốc độ và tránh bị DeepL khóa IP.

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
