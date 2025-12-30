# Whisper API Server 🚀 (v1.6.0)

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker Support](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Whisper API Server** là một giải pháp Transcription (Chuyển đổi âm thanh thành văn bản) và Translation (Dịch thuật) toàn diện, hiệu năng cao. Dự án kết hợp sức mạnh của **Whisper (Faster/Insanely-Fast)**, **Silero VAD**, **Pyannote Diarization** và **UVR (BGM Separation)** để mang lại kết quả chính xác nhất trong thời gian ngắn nhất.

---

## 🌟 Tính năng nổi bật (Key Features)

### 1. Unified Transcription Engine
- **Faster-Whisper**: Mặc định, cân bằng hoàn hảo giữa tốc độ và độ chính xác (CTranslate2).
- **Insanely-Fast-Whisper**: Tận dụng tối đa sức mạnh GPU cho các file âm thanh cực lớn.
- **OpenAI Whisper**: Engine gốc cho sự ổn định tối đa.

### 2. Advanced Audio Processing
- **UVR Separation**: Tự động tách nhạc nền và lời nói (MDX-Net) giúp cải thiện chất lượng nhận diện đáng kể.
- **Diarization**: Phân loại người nói (Speaker Identification) bằng Pyannote Audio.
- **VAD (Voice Activity Detection)**: Lọc bỏ khoảng lặng và nhiễu bằng Silero VAD.

### 3. Professional Translation (Vượt rào IP Block)
- Tích hợp **DeepL**, **DeepLX (Docker)** và **PyDeepLX (Free)**.
- **Batch Translation**: Gộp dòng thông minh (Chunking) giúp giảm 90% số lượng request, tránh bị chặn IP.
- **Auto Delay**: Cơ chế nghỉ ngẫu nhiên giúp duy trì sự ổn định cho các API miễn phí.

### 4. Enterprise Ready
- **WebSocket Real-time**: Theo dõi tiến độ từng % qua WebSocket.
- **YouTube Support**: Xử lý trực tiếp từ link YouTube (Auto-download).
- **Batch Folder Mode**: Xử lý hàng loạt file trong thư mục `inputs`.
- **Professional Swagger UI**: Tài liệu API tích hợp sẵn ví dụ và mô tả chi tiết.

---

## 🏗️ Kiến trúc hệ thống (Architecture)

```mermaid
graph TD
    A[Client App / Web] -- API Request --> B[FastAPI Server]
    B -- Non-blocking Task --> C[Engine Pipeline]
    
    subgraph Pipeline
        C1[UVR Sep] --> C2[VAD Filter]
        C2 --> C3[Whisper Transcribe]
        C3 --> C4[Diarization]
        C4 --> C5[DeepL Translation]
    end
    
    C -- Results --> D[Local Storage / Static]
    C -- Progress --> E[WebSockets]
    E -- Real-time JSON --> A
    A -- Download SRT/VTT/JSON --> D
```

---

## 🚀 Hướng dẫn cài đặt (Installation)

### Cách 1: Cài đặt cục bộ (Local)
Yêu cầu Python 3.11+ và FFmpeg.

```bash
# Clone dự án
git clone https://github.com/thang1834/Whisper-Api.git
cd Whisper-Api

# Cài đặt thư viện
pip install -r requirements.txt
```

### Cách 2: Sử dụng Docker 🐳 (Khuyên dùng)
```bash
docker compose up --build -d
```

---

## ⚙️ Cấu hình (.env Configuration)

Dự án hiện tại đã được **hệ thống hóa toàn bộ tham số** vào file `.env`. Bạn không cần chỉnh sửa code để thay đổi hành vi của server.

| Nhóm | Biến chính | Mô tả |
|------|------------|-------|
| **Server** | `HOST`, `PORT`, `ALLOW_ORIGINS` | Cấu hình mạng và CORS. |
| **Whisper** | `WHISPER_TYPE`, `DEFAULT_MODEL_SIZE` | Chọn engine và kích thước mô hình (large-v3, small...). |
| **VAD** | `DEFAULT_VAD_FILTER` | Bật/tắt bộ lọc giọng nói. |
| **Diarization**| `HF_TOKEN` | Token HuggingFace để chạy Pyannote. |
| **UVR** | `DEFAULT_IS_SEPARATE_BGM` | Tự động tách nhạc nền trước khi dịch. |
| **Translation**| `TRANSLATION_ENGINE` | Chọn `deepl`, `deeplx` hoặc `pydeeplx`. |

---

## 📖 Hướng dẫn sử dụng API

Sau khi khởi chạy, truy cập vào `http://localhost:8000/docs` để xem tài liệu Swagger UI chuyên nghiệp.

### Các Endpoint chính:
- `POST /transcribe`: Dịch file âm thanh tải lên trực tiếp.
- `POST /transcribe/youtube`: Dịch từ link YouTube.
- `POST /transcribe/folder`: Xử lý toàn bộ file trong thư mục `inputs`.
- `POST /translate`: Dịch văn bản hoặc file SRT/VTT/TXT bằng DeepL.
- `GET /health`: Kiểm tra sức khỏe hệ thống và thiết bị (GPU/CPU).

---

## 📄 Tài liệu bổ sung
- **[Benchmarks & Model Guide](benchmarks_guide.md)**: So sánh chi tiết VRAM, tốc độ và chất lượng của các mô hình.

---

## 👤 Tác giả (Author)
**Thang1834** - [GitHub Profile](https://github.com/thang1834/Whisper-Api)

Dự án được phát hành dưới giấy phép **MIT**. Mọi đóng góp (Pull Request) đều được hoan nghênh!
