import os
import ast
import argparse
import uvicorn
import shutil
import time
import asyncio
from tempfile import NamedTemporaryFile
from typing import List, Optional, Dict

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, PlainTextResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from dotenv import load_dotenv

# 1. Load environment variables early
load_dotenv()

# 2. Local Imports
from modules.whisper.whisper_factory import WhisperFactory
from modules.whisper.data_classes import WhisperImpl, TranscriptionPipelineParams, WhisperParams
from modules.utils.paths import (
    FASTER_WHISPER_MODELS_DIR, OUTPUT_DIR, WHISPER_MODELS_DIR,
    INSANELY_FAST_WHISPER_MODELS_DIR, UVR_MODELS_DIR, TRANSLATION_OUTPUT_DIR
)
from modules.utils.subtitle_manager import generate_file, parse_srt, segments_to_srt

# 3. API-specific imports
from modules.api.schemas import (
    TranscriptionOptions, TranscriptionResponse, ResponseFormat, 
    ModelSize, ComputeType, UvrModel, LanguageCode,
    TranslationOptions, DeepLLanguage, TranslationEngine
)
from modules.translation.deepl_inference import DeepLInference
from modules.translation.deeplx_inference import DeepLXInference
from modules.translation.pydeeplx_inference import PyDeepLXInference
from modules.translation.deepl_cli_inference import DeepLCLIInference
from modules.api.utils import LANGUAGE_NAME_TO_CODE, setup_logging

# 4. Logger Setup
logger = setup_logging()

# 5. Connection Manager for WebSockets
class ConnectionManager:
    """
    Manages active WebSocket connections to provide real-time updates to clients.
    """
    def __init__(self):
        # Store connections using request_id as key
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, request_id: str):
        """Accepts a connection and tracks it by request_id."""
        await websocket.accept()
        self.active_connections[request_id] = websocket
        logger.info(f"WebSocket connected for request_id: {request_id}")

    def disconnect(self, request_id: str):
        """Removes a connection from tracking."""
        if request_id in self.active_connections:
            del self.active_connections[request_id]
            logger.info(f"WebSocket disconnected for request_id: {request_id}")

    async def send_progress(self, request_id: str, progress: float, desc: Optional[str] = None, batch_info: Optional[Dict] = None):
        """
        Sends a JSON payload containing progress information to a specific client.
        
        Args:
            request_id: The unique identifier for the transcription job.
            progress: Float 0.0 to 1.0 representing completeness.
            desc: Human-readable description of current status.
            batch_info: Optional dictionary for folder processing (current file, index, etc).
        """
        if request_id in self.active_connections:
            try:
                payload = {
                    "request_id": request_id,
                    "progress": round(progress * 100, 2), # Convert to percentage for UI
                    "desc": desc,
                    "timestamp": time.time()
                }
                if batch_info:
                    payload.update(batch_info)
                await self.active_connections[request_id].send_json(payload)
            except Exception as e:
                logger.warning(f"Failed to send WebSocket message to {request_id}: {e}")

manager = ConnectionManager()

# 6. Progress Bridge (Sync to Async)
class ProgressBridge:
    """
    Bridges synchronous progress calls from the inference engine (running in a thread pool)
    to the asynchronous WebSocket manager (running on the main event loop).
    """
    def __init__(self, request_id: Optional[str], loop: asyncio.AbstractEventLoop, batch_info: Optional[Dict] = None):
        self.request_id = request_id
        self.loop = loop
        self.batch_info = batch_info

    def __call__(self, progress_value: float, desc: Optional[str] = None):
        """
        Intercepts progress updates and schedules them as tasks in the main event loop.
        """
        if self.request_id:
            # We use run_coroutine_threadsafe because the engine runs in a separate thread
            asyncio.run_coroutine_threadsafe(
                manager.send_progress(self.request_id, progress_value, desc, self.batch_info),
                self.loop
            )

# 7. Swagger Metadata
tags_metadata = [
    {
        "name": "Transcription",
        "description": "Convert audio and video files or YouTube links into text with advanced options like VAD, Diarization, and BGM removal.",
    },
    {
        "name": "Translation",
        "description": "Translate subtitles or raw text using DeepL, DeepLX, or PyDeepLX engines.",
    },
    {
        "name": "System",
        "description": "Health checks and system monitoring.",
    },
]

# 8. App Initialization
app = FastAPI(
    title="Whisper-API Professional",
    description="""
# 🚀 High-performance Audio Transcription & Translation API

This API provides a professional interface for OpenAI's Whisper models, enhanced with:
*   **VAD (Voice Activity Detection)**: Clean up silence and noise.
*   **Diarization**: Identify different speakers in a conversation.
*   **BGM Separation**: Remove background music for cleaner vocals.
*   **DeepL Translation**: Professional-grade translation for text and SRT files.

### 📝 Quick Start:
1.  Connect to **WebSocket** `/ws/{request_id}` to track progress.
2.  POST to `/transcribe` with your audio file.
3.  Receive results in JSON, SRT, or VTT format.

Developed by [Thang1834](https://github.com/thang1834).
    """,
    version="1.6.0",
    terms_of_service="https://github.com/thang1834/Whisper-Api",
    contact={
        "name": "Support",
        "url": "https://github.com/thang1834/Whisper-Api/issues",
    },
    license_info={
        "name": "MIT License",
        "url": "https://opensource.org/licenses/MIT",
    },
    openapi_tags=tags_metadata,
)

# 8. Security & CORS (API Key removed as requested)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ast.literal_eval(os.getenv("ALLOW_ORIGINS", "['*']")),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount outputs as static files
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

# Global singletons for inference engines
whisper_inf = None
translation_inf = None
current_engine = None

def get_whisper_inference():
    """Dependency for checking engine Readiness."""
    global whisper_inf
    if whisper_inf is None:
        raise HTTPException(status_code=503, detail="Whisper engine is still initializing or failed to load.")
    return whisper_inf

def get_translation_inference(options: TranslationOptions):
    """Lazily initializes and returns the translation inference engine."""
    global translation_inf, current_engine
    
    engine_type = options.engine
    
    if translation_inf is None or current_engine != engine_type:
        logger.info(f"Initializing Translation Engine: {engine_type}")
        if engine_type == TranslationEngine.DEEPL:
            translation_inf = DeepLInference()
        elif engine_type == TranslationEngine.DEEPLX:
            translation_inf = DeepLXInference()
        elif engine_type == TranslationEngine.PYDEEPLX:
            translation_inf = PyDeepLXInference()
        elif engine_type == TranslationEngine.DEEPL_CLI:
            translation_inf = DeepLCLIInference()
        current_engine = engine_type
    
    # Update languages
    translation_inf.update_model(
        src_lang=options.src_lang.value,
        tgt_lang=options.tgt_lang.value
    )
    return translation_inf

@app.get(
    "/health", 
    tags=["System"], 
    summary="Check API Health Status",
    description="Returns current engine readiness, device (CUDA/CPU), and timestamp."
)
async def health_check():
    """Returns the current status of the API and GPU availability."""
    inference = get_whisper_inference() if whisper_inf else None
    return {
        "status": "healthy" if inference else "initializing",
        "device": inference.device if inference else "unknown",
        "engine_ready": inference is not None,
        "timestamp": time.time()
    }

@app.websocket("/ws/{request_id}")
async def websocket_endpoint(websocket: WebSocket, request_id: str):
    """
    WebSocket endpoint for real-time progress updates.
    Clients should connect here first before triggering long tasks.
    """
    await manager.connect(websocket, request_id)
    try:
        while True:
            # Maintain the connection. Clients can send hearbeats if needed.
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(request_id)
    except Exception as e:
        logger.error(f"WebSocket error for {request_id}: {e}")
        manager.disconnect(request_id)

from modules.utils.files_manager import get_media_files
from modules.utils.youtube_manager import get_ytdata, get_ytaudio
from modules.whisper.data_classes import VadParams, DiarizationParams, BGMSeparationParams, TranscriptionPipelineParams

def build_pipeline_params(options: TranscriptionOptions, device: str) -> TranscriptionPipelineParams:
    """Helper to build consistent pipeline parameters from API options."""
    lang_code = LANGUAGE_NAME_TO_CODE.get(options.lang.value, "auto")
    
    whisper_params = WhisperParams(
        model_size=options.model_size.value,
        lang=lang_code if lang_code != "auto" else None,
        is_translate=options.is_translate,
        beam_size=options.beam_size,
        log_prob_threshold=options.log_prob_threshold,
        no_speech_threshold=options.no_speech_threshold,
        best_of=options.best_of,
        patience=options.patience,
        temperature=options.temperature,
        compute_type=options.compute_type.value,
        condition_on_previous_text=options.condition_on_previous_text,
        batch_size=options.batch_size,
        chunk_length=options.chunk_length
    )
    
    return TranscriptionPipelineParams(
        whisper=whisper_params,
        vad=VadParams(
            vad_filter=options.vad_filter,
            threshold=options.vad_threshold,
            min_speech_duration_ms=options.min_speech_duration_ms,
            max_speech_duration_s=options.max_speech_duration_s,
            min_silence_duration_ms=options.min_silence_duration_ms,
            speech_pad_ms=options.speech_pad_ms
        ),
        diarization=DiarizationParams(
            is_diarize=options.is_diarize,
            hf_token=options.hf_token if options.hf_token else os.getenv("HF_TOKEN", ""),
            diarization_device=os.getenv("DIARIZATION_DEVICE", device)
        ),
        bgm_separation=BGMSeparationParams(
            is_separate_bgm=options.is_separate_bgm,
            uvr_model_size=options.uvr_model_size.value,
            uvr_device=os.getenv("UVR_DEVICE", device),
            save_file=options.save_file
        )
    )

@app.post(
    "/transcribe/folder",
    summary="Batch Transcribe Folder",
    description="""
Process a whole folder of media files sequentially. 
- **Sequential processing** ensures no VRAM overflow.
- **WebSocket** support for multi-file progress tracking.
- Output files are saved to the server's output directory.
    """,
    tags=["Transcription"]
)
async def transcribe_folder(
    folder_path: str = Form(os.getenv("INPUT_DIR", "inputs"), description="Local server path to process."),
    options: TranscriptionOptions = Depends(TranscriptionOptions.as_form)
):
    """
    Scans a folder for media files and processes them sequentially.
    Progress is reported via WebSocket if request_id is provided.
    """
    inference = get_whisper_inference()
    
    # Resolve the absolute path to avoid ambiguity
    abs_folder_path = os.path.abspath(folder_path)
    if not os.path.exists(abs_folder_path):
        raise HTTPException(status_code=404, detail=f"Folder not found: {abs_folder_path}")
    
    # Filter for supported extensions using built-in utility
    files = get_media_files(abs_folder_path)
    if not files:
        return {"message": "No media files found in the folder.", "files_processed": 0}

    logger.info(f"Starting batch processing for {len(files)} files in {abs_folder_path}")
    
    total_files = len(files)
    processed_results = []
    loop = asyncio.get_event_loop()

    # Sequential processing to prevent VRAM overflow
    for index, file_path in enumerate(files):
        current_file_name = os.path.basename(file_path)
        batch_info = {
            "current_file": current_file_name,
            "file_index": index + 1,
            "total_files": total_files
        }
        
        # Bridge progress for this specific file in the batch
        progress_bridge = ProgressBridge(options.request_id, loop, batch_info)
        
        try:
            logger.info(f"Batch Processing [{index+1}/{total_files}]: {current_file_name}")
            
            # Prepare pipeline parameters
            pipeline_params = build_pipeline_params(options, inference.device)

            # Offload heavy ML task to thread pool
            segments, time_for_task = await run_in_threadpool(
                inference.run,
                file_path,                
                progress_bridge,
                options.response_format.value, 
                options.add_timestamp,         
                progress_bridge,
                *pipeline_params.to_list()     
            )
            
            # Generate and save output files
            file_name_base = os.path.splitext(current_file_name)[0]
            generate_file(
                output_dir=inference.output_dir, output_file_name=file_name_base, output_format=options.response_format.value,
                result=segments, add_timestamp=options.add_timestamp, highlight_words=False
            )
            
            processed_results.append({
                "file": current_file_name,
                "status": "success",
                "time": round(time_for_task, 2)
            })

        except Exception as e:
            logger.error(f"Failed to process {current_file_name}: {e}")
            processed_results.append({
                "file": current_file_name,
                "status": "error",
                "message": str(e)
            })

    # Final notification to WebSocket
    if options.request_id:
        await manager.send_progress(options.request_id, 1.0, "Batch Processing Finished.")

    return {
        "message": "Batch processing completed",
        "total_files": total_files,
        "results": processed_results
    }

@app.post(
    "/transcribe",
    summary="Upload & Transcribe File",
    description="""
Upload a single audio/video file and get the transcription.
- Supports **JSON, SRT, VTT, and TXT** formats.
- Real-time progress updates via **WebSocket**.
- Advanced preprocessing (VAD, UVR) available.
    """,
    response_model=TranscriptionResponse,
    tags=["Transcription"]
)
async def transcribe(
    file: UploadFile = File(..., description="The media file to transcribe."),
    options: TranscriptionOptions = Depends(TranscriptionOptions.as_form)
):
    """
    Handles single file uploads. Saves file to a temporary location before processing.
    """
    inference = get_whisper_inference()
    logger.info(f"Received transcription request for {file.filename}")
    
    # Save UploadFile to disk temporarily
    suffix = os.path.splitext(file.filename)[1]
    with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        shutil.copyfileobj(file.file, temp_file)
        temp_file_path = temp_file.name

    try:        
        # Build pipeline configuration
        pipeline_params = build_pipeline_params(options, inference.device)
        
        # Setup real-time progress push
        loop = asyncio.get_event_loop()
        progress_bridge = ProgressBridge(options.request_id, loop)

        logger.info(f"Starting inference Thread Pool for {file.filename}")
        
        # Execute in ThreadPool to stay async and non-blocking
        segments, time_for_task = await run_in_threadpool(
            inference.run,
            temp_file_path,                
            progress_bridge,
            options.response_format.value, 
            options.add_timestamp,         
            progress_bridge,
            *pipeline_params.to_list()     
        )

        logger.info(f"Completed {file.filename} in {time_for_task:.2f}s")
        if options.request_id:
            await manager.send_progress(options.request_id, 1.0, "Finished.")

        # Return formatted response
        if options.response_format == ResponseFormat.JSON:
            result = {"segments": [seg.model_dump() for seg in segments], "time_for_task": time_for_task}
            return JSONResponse(content=result)
        
        elif options.response_format in [ResponseFormat.SRT, ResponseFormat.VTT, ResponseFormat.TXT]:
            output_dir = inference.output_dir
            file_name_base = os.path.splitext(file.filename)[0]
            subtitle_content, _ = generate_file(
                output_dir=output_dir, output_file_name=file_name_base, output_format=options.response_format.value,
                result=segments, add_timestamp=options.add_timestamp, highlight_words=False
            )
            return PlainTextResponse(content=subtitle_content)

    except Exception as e:
        logger.error(f"Processing Error: {str(e)}")
        if options.request_id:
            await manager.send_progress(options.request_id, 0, f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    finally:
        # Cleanup temporary files
        if os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception as e:
                logger.warning(f"Failed to delete temp file {temp_file_path}: {e}")

@app.post(
    "/transcribe/youtube",
    summary="Transcribe YouTube Video",
    description="""
Extract audio from a YouTube URL and transcribe it directly.
- Uses **pytubefix** for reliable downloading.
- Automatically handles temporary file cleanup.
- Same advanced pipeline options as local file transcription.
    """,
    tags=["Transcription"]
)
async def transcribe_youtube(
    youtube_url: str = Form(..., description="YouTube video URL."),
    options: TranscriptionOptions = Depends(TranscriptionOptions.as_form)
):
    """
    Downloads audio from YouTube and processes it.
    """
    inference = get_whisper_inference()
    logger.info(f"Received YouTube request: {youtube_url}")
    
    # Bridge to WebSocket if request_id exists
    loop = asyncio.get_event_loop()
    progress_bridge = ProgressBridge(options.request_id, loop)

    yt_audio_path = None
    try:
        # Download audio from YouTube (pytubefix)
        progress_bridge(0.05, "Downloading YouTube audio...")
        yt = await run_in_threadpool(get_ytdata, youtube_url)
        yt_audio_path = await run_in_threadpool(get_ytaudio, yt)
        
        if not yt_audio_path or not os.path.exists(yt_audio_path):
            raise HTTPException(status_code=400, detail="Failed to download YouTube audio.")

        # Build pipeline configuration
        pipeline_params = build_pipeline_params(options, inference.device)
        
        # Execute Transcription
        segments, time_for_task = await run_in_threadpool(
            inference.run,
            yt_audio_path,                
            progress_bridge,
            options.response_format.value, 
            options.add_timestamp,         
            progress_bridge,
            *pipeline_params.to_list()     
        )

        # Generate result file content or JSON
        file_name_base = "".join([c if c.isalnum() else "_" for c in yt.title])
        
        if options.response_format == ResponseFormat.JSON:
            result = {"title": yt.title, "segments": [seg.model_dump() for seg in segments], "time_for_task": time_for_task}
            return JSONResponse(content=result)
        else:
            subtitle_content, file_path = generate_file(
                output_dir=inference.output_dir, output_file_name=file_name_base, output_format=options.response_format.value,
                result=segments, add_timestamp=options.add_timestamp, highlight_words=False
            )
            return PlainTextResponse(content=subtitle_content)

    except Exception as e:
        logger.error(f"YouTube Transcription Error: {str(e)}")
        if options.request_id:
            await manager.send_progress(options.request_id, 0, f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"YouTube transcription failed: {str(e)}")
    finally:
        # Cleanup YouTube temporary file
        if yt_audio_path and os.path.exists(yt_audio_path):
            try:
                os.remove(yt_audio_path)
            except Exception as e:
                logger.warning(f"Failed to delete YouTube temp file {yt_audio_path}: {e}")

@app.post(
    "/translate",
    summary="Translate Text or Subtitles",
    description="""
Translate raw text or an SRT file using professional translation engines.
- **DeepL**: Official API (requires key).
- **DeepLX / PyDeepLX**: Free community-driven engines.
- Automatic SRT parsing and reassembling.
    """,
    tags=["Translation"]
)
async def translate(
    text: Optional[str] = Form(None, description="Raw text to translate."),
    file: Optional[UploadFile] = File(None, description="SRT file to translate."),
    options: TranslationOptions = Depends(TranslationOptions.as_form)
):
    """
    Handles translation requests. If a file is provided, it parses SRT and translates each segment.
    If text is provided, it translates the text directly.
    """
    if not text and not file:
        raise HTTPException(status_code=400, detail="Either 'text' or 'file' must be provided.")

    # Initialize/Get Translation engine
    translator = await run_in_threadpool(get_translation_inference, options)
    loop = asyncio.get_event_loop()
    progress_bridge = ProgressBridge(options.request_id, loop)

    async def do_translation(target_text: str):
        # Engine handles auto-detection internally
        return await run_in_threadpool(translator.translate, target_text)

    start_time = time.time()
    try:
        if file:
            logger.info(f"Translating SRT file: {file.filename} -> {options.tgt_lang.value}")
            content = await file.read()
            srt_content = content.decode("utf-8")
            segments = parse_srt(srt_content)
            total = len(segments)
            
            # Extract all text segments
            texts_to_translate = [seg.text for seg in segments]
            
            # Batch translate everything in one (or few) requests
            progress_bridge(0.1, f"Translating {total} segments in batch...")
            
            translated_texts = await run_in_threadpool(translator.translate_batch, texts_to_translate)
            
            # Re-assign translated text to segments
            for seg, translated_text in zip(segments, translated_texts):
                seg.text = translated_text
            
            translated_segments = segments
            progress_bridge(0.9, "Reassembling SRT...")

            # Generate new SRT content
            result_srt, saved_path = generate_file(
                output_dir=TRANSLATION_OUTPUT_DIR,
                output_file_name=os.path.splitext(file.filename)[0],
                output_format="srt",
                result=translated_segments,
                add_timestamp=options.add_timestamp
            )
            logger.info(f"Translated SRT saved to: {saved_path}")
            
            # Send final time if request_id exists
            time_for_task = time.time() - start_time
            if options.request_id:
                await manager.send_progress(options.request_id, 1.0, f"Finished in {time_for_task:.2f}s")

            return PlainTextResponse(content=result_srt)

        else:
            logger.info(f"Translating raw text ({len(text)} chars) -> {options.tgt_lang.value}")
            progress_bridge(0.5, "Translating text...")
            result = await do_translation(text)
            
            # Optionally save raw text translation as well
            if options.add_timestamp:
                file_name = f"translation_{int(time.time())}.txt"
                save_path = os.path.join(TRANSLATION_OUTPUT_DIR, file_name)
                with open(save_path, "w", encoding="utf-8") as f:
                    f.write(result)
                logger.info(f"Raw text translation saved to: {save_path}")

            time_for_task = time.time() - start_time
            progress_bridge(1.0, f"Finished in {time_for_task:.2f}s")
            
            return JSONResponse(content={
                "translated_text": result,
                "time_for_task": round(time_for_task, 2)
            })

    except Exception as e:
        logger.error(f"Translation Error: {str(e)}")
        if options.request_id:
            await manager.send_progress(options.request_id, 0, f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Translation failed: {str(e)}")


def main():
    """Main entry point for starting the server."""
    parser = argparse.ArgumentParser(description="Whisper API Server")
    parser.add_argument('--host', type=str, default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument('--port', type=int, default=int(os.getenv("PORT", 8000)))
    parser.add_argument('--whisper_type', type=str, default=os.getenv("WHISPER_TYPE", WhisperImpl.FASTER_WHISPER.value),
                        choices=[item.value for item in WhisperImpl])
    parser.add_argument('--whisper_model_dir', type=str, default=os.getenv("WHISPER_MODEL_DIR", WHISPER_MODELS_DIR))
    parser.add_argument('--faster_whisper_model_dir', type=str, default=os.getenv("FASTER_WHISPER_MODEL_DIR", FASTER_WHISPER_MODELS_DIR))
    parser.add_argument('--insanely_fast_whisper_model_dir', type=str, default=os.getenv("INSANELY_FAST_WHISPER_MODEL_DIR", INSANELY_FAST_WHISPER_MODELS_DIR))
    parser.add_argument('--uvr_model_dir', type=str, default=os.getenv("UVR_MODEL_DIR", UVR_MODELS_DIR))
    parser.add_argument('--output_dir', type=str, default=os.getenv("OUTPUT_DIR", OUTPUT_DIR))
    
    args = parser.parse_args()

    # Pre-check dependencies for faster-whisper
    if args.whisper_type == WhisperImpl.FASTER_WHISPER.value:
        try:
            import av
            import faster_whisper
        except ImportError:
            logger.warning("faster-whisper dependencies not found. Falling back to openai-whisper.")
            args.whisper_type = WhisperImpl.WHISPER.value

    # Initialize Singleton Inference Engine
    global whisper_inf
    try:
        whisper_inf = WhisperFactory.create_whisper_inference(
            whisper_type=args.whisper_type, whisper_model_dir=args.whisper_model_dir,
            faster_whisper_model_dir=args.faster_whisper_model_dir, insanely_fast_whisper_model_dir=args.insanely_fast_whisper_model_dir,
            uvr_model_dir=args.uvr_model_dir, output_dir=args.output_dir,
        )
        logger.info(f"Whisper engine ({args.whisper_type}) initialized successfully on {whisper_inf.device}")
    except Exception as e:
        logger.error(f"Critical Error: Failed to initialize Whisper engine: {e}")
    
    # Run Uvicorn Server
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")

if __name__ == "__main__":
    main()
