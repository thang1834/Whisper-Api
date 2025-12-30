import os
import logging

# Mapping from Full Name to ISO Code
LANGUAGE_NAME_TO_CODE = {
    "Auto Detection": "auto",
    "English": "english",
    "Vietnamese": "vietnamese",
    "Japanese": "japanese",
    "Chinese": "chinese",
    "Korean": "korean",
    "French": "french",
    "German": "german",
    "Spanish": "spanish",
    "Russian": "russian",
    "Italian": "italian",
    "Portuguese": "portuguese",
    "Thai": "thai",
    "Indonesian": "indonesian",
    "Hindi": "hindi"
}

def setup_logging():
    log_level_str = os.getenv("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_str, logging.INFO)
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger("WhisperAPI")
