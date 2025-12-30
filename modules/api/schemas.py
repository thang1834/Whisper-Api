import os
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict
from fastapi import Form
from modules.whisper.data_classes import Segment
from modules.utils.cli_manager import str2bool

def get_env_bool(key, default):
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return str2bool(val)
    except:
        return default

def get_env_float(key, default):
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return float(val)
    except:
        return default

def get_env_int(key, default):
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return int(val)
    except:
        return default

from modules.utils.constants import *
from modules.translation.languages import DEEPL_AVAILABLE_LANGS

class TranslationEngine(str, Enum):
    DEEPL = "deepl"
    DEEPLX = "deeplx"
    PYDEEPLX = "pydeeplx"

# Dynamically create Enum for DeepL Languages
_deepl_lang_dict = {"AUTO": "auto"}
for name, code in DEEPL_AVAILABLE_LANGS.items():
    # Clean up name for Enum member (remove special chars, spaces to underscores)
    clean_name = name.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_").replace("'", "").replace(",", "").upper()
    _deepl_lang_dict[clean_name] = code

DeepLLanguage = Enum("DeepLLanguage", _deepl_lang_dict)

class ResponseFormat(str, Enum):
    JSON = "json"
    SRT = "srt"
    VTT = "vtt"
    TXT = "txt"

class ModelSize(str, Enum):
    TINY = "tiny"
    BASE = "base"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    LARGE_V2 = "large-v2"
    LARGE_V3 = "large-v3"

class ComputeType(str, Enum):
    FLOAT16 = "float16"
    FLOAT32 = "float32"
    INT8 = "int8"

class UvrModel(str, Enum):
    UVR_MDX_NET_Inst_HQ_4 = "UVR-MDX-NET-Inst_HQ_4"
    UVR_MDX_NET_Inst_3 = "UVR-MDX-NET-Inst_3"

# DeepL doesn't need a model size selection in the same way NLLB did

class LanguageCode(str, Enum):
    AUTO = "Auto Detection"
    ENGLISH = "English"
    VIETNAMESE = "Vietnamese"
    JAPANESE = "Japanese"
    CHINESE = "Chinese"
    KOREAN = "Korean"
    FRENCH = "French"
    GERMAN = "German"
    SPANISH = "Spanish"
    RUSSIAN = "Russian"
    ITALIAN = "Italian"
    PORTUGUESE = "Portuguese"
    THAI = "Thai"
    INDONESIAN = "Indonesian"
    HINDI = "Hindi"

class TranscriptionOptions(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    """
    Options for transcription.
    """
    model_size: ModelSize = Field(ModelSize.LARGE_V2, description="Model size to use.")
    lang: LanguageCode = Field(LanguageCode.AUTO, description="Language code.")
    is_translate: bool = Field(False, description="Translate to English?")
    beam_size: int = Field(5, description="Beam size.")
    log_prob_threshold: float = Field(-1.0, description="Log probability threshold.")
    no_speech_threshold: float = Field(0.6, description="No speech threshold.")
    best_of: int = Field(5, description="Best of candidates.")
    patience: float = Field(1.0, description="Patience value.")
    temperature: float = Field(0.0, description="Sampling temperature.")
    response_format: ResponseFormat = Field(ResponseFormat.JSON, description="Output format.")
    add_timestamp: bool = Field(True, description="Add timestamp to filename if saving.")
    compute_type: ComputeType = Field(ComputeType.FLOAT16, description="Computation type for performance/accuracy balance.")
    
# --- Advanced Decoding ---
    condition_on_previous_text: bool = Field(True, description="Use previous output as prompt for next window.")
    
    # Advanced Filtering & Processing
    vad_filter: bool = Field(False, description="Enable Silero VAD to remove silence and reduce noise.")
    vad_threshold: float = Field(0.5, description="VAD threshold.")
    min_speech_duration_ms: int = Field(250, description="Min speech duration in ms.")
    max_speech_duration_s: float = Field(3600.0, description="Max speech duration in s.")
    min_silence_duration_ms: int = Field(2000, description="Min silence duration in ms.")
    speech_pad_ms: int = Field(400, description="Speech padding in ms.")
    
    # Performance
    batch_size: int = Field(24, description="Batch size for processing.")
    chunk_length: int = Field(30, description="Chunk length in seconds.")
    
    # Speaker Identification
    is_diarize: bool = Field(False, description="Enable Speaker Diarization to label who is speaking.")
    hf_token: str = Field("", description="Required for Diarization: HuggingFace access token for pyannote models.")
    
    # Background Music Separation (UVR)
    is_separate_bgm: bool = Field(False, description="Use UVR to separate vocals from background music.")
    uvr_model_size: UvrModel = Field(UvrModel.UVR_MDX_NET_Inst_HQ_4, description="Specific UVR model to use for separation.")
    save_file: bool = Field(False, description="Whether to save the intermediate separated audio files (e.g., vocal.wav, instrumental.wav).")
    request_id: Optional[str] = Field(None, description="Unique ID to track progress via WebSockets.")

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "model_size": "large-v3",
                "lang": "Vietnamese",
                "is_translate": False,
                "response_format": "json",
                "vad_filter": True,
                "is_diarize": False,
                "is_separate_bgm": False
            }
        }
    )

    @classmethod
    def as_form(
        cls,
        model_size: ModelSize = Form(os.getenv("DEFAULT_MODEL_SIZE", ModelSize.LARGE_V2.value), description="Model size to use."),
        lang: LanguageCode = Form(os.getenv("DEFAULT_LANG", LanguageCode.AUTO.value), description="Language code."),
        is_translate: bool = Form(get_env_bool("DEFAULT_IS_TRANSLATE", False), description="Translate to English?"),
        beam_size: int = Form(get_env_int("DEFAULT_BEAM_SIZE", 5), description="Beam size for decoding."),
        log_prob_threshold: float = Form(get_env_float("DEFAULT_LOG_PROB_THRESHOLD", -1.0), description="Log probability threshold."),
        no_speech_threshold: float = Form(get_env_float("DEFAULT_NO_SPEECH_THRESHOLD", 0.6), description="No speech threshold."),
        best_of: int = Form(get_env_int("DEFAULT_BEST_OF", 5), description="Best of candidates."),
        patience: float = Form(get_env_float("DEFAULT_PATIENCE", 1.0), description="Patience value."),
        temperature: float = Form(get_env_float("DEFAULT_TEMPERATURE", 0.0), description="Sampling temperature."),
        condition_on_previous_text: bool = Form(get_env_bool("DEFAULT_CONDITION_ON_PREVIOUS_TEXT", True), description="Condition on previous text."),
        response_format: ResponseFormat = Form(os.getenv("DEFAULT_RESPONSE_FORMAT", ResponseFormat.JSON.value), description="Output format."),
        add_timestamp: bool = Form(get_env_bool("DEFAULT_ADD_TIMESTAMP", False), description="Add timestamp to filename."),
        compute_type: ComputeType = Form(os.getenv("DEFAULT_COMPUTE_TYPE", ComputeType.FLOAT16.value), description="Computation type."),
        
        # VAD
        vad_filter: bool = Form(get_env_bool("DEFAULT_VAD_FILTER", False), description="Enable Silero VAD Filter."),
        vad_threshold: float = Form(get_env_float("DEFAULT_VAD_THRESHOLD", 0.5), description="VAD Threshold."),
        min_speech_duration_ms: int = Form(get_env_int("DEFAULT_VAD_MIN_SPEECH_DURATION_MS", 250), description="Min speech duration (ms)."),
        max_speech_duration_s: float = Form(get_env_float("DEFAULT_VAD_MAX_SPEECH_DURATION_S", 3600.0), description="Max speech duration (s)."),
        min_silence_duration_ms: int = Form(get_env_int("DEFAULT_VAD_MIN_SILENCE_DURATION_MS", 2000), description="Min silence duration (ms)."),
        speech_pad_ms: int = Form(get_env_int("DEFAULT_VAD_SPEECH_PAD_MS", 400), description="Speech padding (ms)."),
        
        # Performance
        batch_size: int = Form(get_env_int("DEFAULT_BATCH_SIZE", 24), description="Batch size."),
        chunk_length: int = Form(get_env_int("DEFAULT_CHUNK_LENGTH", 30), description="Chunk length (s)."),
        
        # Diarization
        is_diarize: bool = Form(get_env_bool("DEFAULT_IS_DIARIZE", False), description="Identify different speakers."),
        hf_token: str = Form(os.getenv("HF_TOKEN", ""), description="HF Token for Diarization."),
        
        # UVR
        is_separate_bgm: bool = Form(get_env_bool("DEFAULT_IS_SEPARATE_BGM", False), description="Remove background music."),
        uvr_model_size: UvrModel = Form(os.getenv("DEFAULT_UVR_MODEL_SIZE", UvrModel.UVR_MDX_NET_Inst_HQ_4.value), description="UVR model size."),
        save_file: bool = Form(get_env_bool("DEFAULT_SAVE_FILE", False), description="Save separated files?"),
        request_id: Optional[str] = Form(None, description="Request ID for WebSocket progress tracking."),
    ):
        """
        Dependency Injection method for FastAPI Form data.
        """
        return cls(
            model_size=model_size,
            lang=lang,
            is_translate=is_translate,
            beam_size=beam_size,
            log_prob_threshold=log_prob_threshold,
            no_speech_threshold=no_speech_threshold,
            best_of=best_of,
            patience=patience,
            temperature=temperature,
            condition_on_previous_text=condition_on_previous_text,
            response_format=response_format,
            add_timestamp=add_timestamp,
            compute_type=compute_type,
            vad_filter=vad_filter,
            vad_threshold=vad_threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            max_speech_duration_s=max_speech_duration_s,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
            batch_size=batch_size,
            chunk_length=chunk_length,
            is_diarize=is_diarize,
            hf_token=hf_token,
            is_separate_bgm=is_separate_bgm,
            uvr_model_size=uvr_model_size,
            save_file=save_file,
            request_id=request_id
        )

class TranslationOptions(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    """
    Options for text/subtitle translation using DeepL or DeepLX.
    """
    engine: TranslationEngine = Field(TranslationEngine.DEEPL, description="Translation engine to use.")
    src_lang: DeepLLanguage = Field(DeepLLanguage.AUTO, description="Source language (or 'AUTO' for detection).")
    tgt_lang: DeepLLanguage = Field(DeepLLanguage.VIETNAMESE, description="Target language.")
    add_timestamp: bool = Field(True, description="Add timestamp to filename if saving.")
    request_id: Optional[str] = Field(None, description="Unique ID to track progress via WebSockets.")

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "engine": "pydeeplx",
                "src_lang": "auto",
                "tgt_lang": "VIETNAMESE",
                "add_timestamp": False
            }
        }
    )

    @classmethod
    def as_form(
        cls,
        engine: TranslationEngine = Form(os.getenv("TRANSLATION_ENGINE", TranslationEngine.DEEPL.value), description="Translation engine."),
        src_lang: DeepLLanguage = Form(os.getenv("DEFAULT_DEEPL_SRC_LANG", "auto"), description="Source language (or 'auto')."),
        tgt_lang: DeepLLanguage = Form(os.getenv("DEFAULT_DEEPL_TGT_LANG", DeepLLanguage.VIETNAMESE.name), description="Target language."),
        add_timestamp: bool = Form(get_env_bool("DEFAULT_ADD_TIMESTAMP", False), description="Add timestamp to filename."),
        request_id: Optional[str] = Form(None, description="Request ID for WebSocket progress tracking."),
    ):
        return cls(
            engine=engine,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            add_timestamp=add_timestamp,
            request_id=request_id
        )

class TranscriptionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    segments: List[Segment] = Field(..., description="List of transcribed segments.")
    time_for_task: float = Field(..., description="Time taken for transcription in seconds.")
