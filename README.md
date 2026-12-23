**English** | [Tiếng Việt](README-vi.md)

# Whisper API Server

A self-hosted, high-performance speech-to-text and subtitle translation API built on FastAPI. It combines multiple Whisper engines with voice activity detection, speaker diarization, background-music separation, and DeepL translation in one pipeline, with real-time progress over WebSockets.

<!-- TODO(demo): add screenshot/GIF of Swagger UI or a transcription job with WebSocket progress here -->

## Features

- **Three transcription engines** — Faster-Whisper (CTranslate2, default), Insanely-Fast-Whisper (GPU throughput for very large files), and OpenAI Whisper (reference implementation).
- **Audio preprocessing** — UVR/MDX-Net background-music separation, Silero VAD silence filtering, and Pyannote speaker diarization.
- **Subtitle translation** — DeepL, DeepLX, PyDeepLX, and a Playwright-based DeepL browser engine, with smart chunking for long SRT files and rate-limit (HTTP 429) protection.
- **Multiple input modes** — direct file upload, YouTube URL, and batch processing of an `inputs/` folder.
- **Real-time progress** — per-percent job updates over WebSocket.
- **Interactive API docs** — Swagger UI with examples at `/docs`.

## Tech Stack

Python 3.11 · FastAPI · Uvicorn · PyTorch 2.8 (CUDA 12.8) · Faster-Whisper · Transformers · Pyannote Audio · Playwright · Docker

## Getting Started

Requirements: Python 3.11+, FFmpeg, and (recommended) an NVIDIA GPU.

```bash
git clone https://github.com/thang1834/Whisper-Api.git
cd Whisper-Api
pip install -r requirements.txt
python api_server.py
```

Or with Docker (recommended):

```bash
docker compose up --build -d
```

Then open `http://localhost:8000/docs`.

> **Security note:** copy `.env.example` to `.env` and fill in your own values. Never commit a real `.env` — it may contain tokens such as `HF_TOKEN` or `DEEPLX_TOKEN`.

## Configuration

All behavior is controlled through `.env`; no code changes needed.

| Group | Variables | Purpose |
|---|---|---|
| Server | `HOST`, `PORT`, `ALLOW_ORIGINS` | Bind address and CORS |
| Whisper | `WHISPER_TYPE`, `DEFAULT_MODEL_SIZE` | Engine and model size (`large`, `large-v2`, `large-v3`) |
| VAD | `DEFAULT_VAD_FILTER` | Toggle voice activity detection |
| Diarization | `HF_TOKEN` | Hugging Face token for Pyannote |
| UVR | `DEFAULT_IS_SEPARATE_BGM` | Separate background music before transcription |
| Translation | `TRANSLATION_ENGINE`, `DEEPLX_TOKEN` | `deepl` / `deeplx` / `pydeeplx` / `deepl_cli` |

## API Overview

| Endpoint | Description |
|---|---|
| `POST /transcribe` | Transcribe an uploaded audio/video file |
| `POST /transcribe/youtube` | Transcribe from a YouTube URL |
| `POST /transcribe/folder` | Batch-process the `inputs/` folder |
| `POST /translate` | Translate text or SRT/VTT/TXT subtitles |
| `GET /health` | Service and device (GPU/CPU) health check |

See `benchmarks_guide.md` for VRAM, speed, and quality comparisons across models.

## Architecture

```mermaid
graph TD
    A[Client] -->|REST| B[FastAPI Server]
    B --> C[Pipeline]
    subgraph Pipeline
        C1[UVR Separation] --> C2[VAD Filter] --> C3[Whisper Transcribe]
        C3 --> C4[Diarization] --> C5[DeepL Translation]
    end
    C --> D[Local Storage: SRT / VTT / JSON]
    C -->|WebSocket progress| A
```

## License

MITNC-1.0 (source-available, not OSI-approved; earlier releases keep old license) - see [`LICENSE`](LICENSE).

## Author

**Thang Duc Nguyen** — [github.com/thang1834](https://github.com/thang1834)
