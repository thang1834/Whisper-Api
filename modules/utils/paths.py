import os

WEBUI_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Generic Models Directory
MODELS_DIR = os.getenv("MODELS_DIR", os.path.join(WEBUI_DIR, "models"))

# Whisper Related
WHISPER_MODELS_DIR = os.getenv("WHISPER_MODEL_DIR", os.path.join(MODELS_DIR, "Whisper"))
FASTER_WHISPER_MODELS_DIR = os.getenv("FASTER_WHISPER_MODEL_DIR", os.path.join(WHISPER_MODELS_DIR, "faster-whisper"))
INSANELY_FAST_WHISPER_MODELS_DIR = os.getenv("INSANELY_FAST_WHISPER_MODEL_DIR", os.path.join(WHISPER_MODELS_DIR, "insanely-fast-whisper"))

# Other Models
DIARIZATION_MODELS_DIR = os.getenv("DIARIZATION_MODEL_DIR", os.path.join(MODELS_DIR, "Diarization"))
UVR_MODELS_DIR = os.getenv("UVR_MODEL_DIR", os.path.join(MODELS_DIR, "UVR", "MDX_Net_Models"))

# Configs
CONFIGS_DIR = os.path.join(WEBUI_DIR, "configs")
DEFAULT_PARAMETERS_CONFIG_PATH = os.path.join(CONFIGS_DIR, "default_parameters.yaml")
I18N_YAML_PATH = os.path.join(CONFIGS_DIR, "translation.yaml")

# Outputs
OUTPUT_DIR = os.getenv("OUTPUT_DIR", os.path.join(WEBUI_DIR, "outputs"))
TRANSLATION_OUTPUT_DIR = os.getenv("TRANSLATION_OUTPUT_DIR", os.path.join(OUTPUT_DIR, "translations"))
UVR_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "UVR")
UVR_INSTRUMENTAL_OUTPUT_DIR = os.path.join(UVR_OUTPUT_DIR, "instrumental")
UVR_VOCALS_OUTPUT_DIR = os.path.join(UVR_OUTPUT_DIR, "vocals")
for dir_path in [MODELS_DIR,
                 WHISPER_MODELS_DIR,
                 FASTER_WHISPER_MODELS_DIR,
                 INSANELY_FAST_WHISPER_MODELS_DIR,
                 DIARIZATION_MODELS_DIR,
                 UVR_MODELS_DIR,
                 CONFIGS_DIR,
                 OUTPUT_DIR,
                 TRANSLATION_OUTPUT_DIR,
                 UVR_INSTRUMENTAL_OUTPUT_DIR,
                 UVR_VOCALS_OUTPUT_DIR]:
    os.makedirs(dir_path, exist_ok=True)
