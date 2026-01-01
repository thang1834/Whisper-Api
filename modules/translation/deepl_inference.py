import os
import deepl
import logging
from typing import List, Optional
import gradio as gr
from dotenv import load_dotenv

from modules.translation.translation_base import TranslationBase
from modules.translation.languages import DEEPL_AVAILABLE_LANGS
from modules.utils.paths import TRANSLATION_OUTPUT_DIR

load_dotenv()

logger = logging.getLogger("WhisperAPI")

class DeepLInference(TranslationBase):
    def __init__(self,
                 output_dir: str = TRANSLATION_OUTPUT_DIR
                 ):
        super().__init__(
            model_dir="", 
            output_dir=output_dir
        )
        self.api_key = os.getenv("DEEPL_API_KEY") or os.getenv("DEEPL_AUTH_KEY")
        self.server_url = os.getenv("DEEPL_SERVER_URL", "https://api-free.deepl.com")
        
        if not self.api_key:
            logger.warning("DEEPL_API_KEY not found in environment variables.")
            self.translator = None
        else:
            try:
                self.translator = deepl.Translator(self.api_key, server_url=self.server_url)
            except Exception as e:
                logger.error(f"Error initializing DeepL translator: {e}")
                self.translator = None

    def translate(self, text: str) -> str:
        if not text or text.strip() == "":
            return ""
        
        results = self.translate_batch([text])
        return results[0] if results else ""

    def translate_batch(self, texts: List[str]) -> List[str]:
        if not texts:
            return []
        
        if not self.translator:
            return ["[Error: DeepL API Key not configured]"] * len(texts)

        try:
            # DeepL handles list of strings efficiently
            results = self.translator.translate_text(
                texts, 
                target_lang=self.tgt_lang,
                source_lang=self.src_lang if self.src_lang != "auto" else None
            )
            return [result.text for result in results]
        except Exception as e:
            logger.error(f"DeepL Translation Error: {e}")
            return [f"[Translation Error: {e}]"] * len(texts)

    def update_model(self,
                      src_lang: str,
                      tgt_lang: str,
                      progress: gr.Progress = gr.Progress()
                      ):
        """
        Updates the target and source languages for translation.
        """
        # Mapping from our app's language names/codes to DeepL codes
        # DeepL target languages: 'EN-US', 'EN-GB', 'DE', 'FR', 'ES', 'IT', 'JA', 'ZH', 'VI', etc.
        # This mapping should be robust.
        
        def map_to_deepl(lang: str) -> str:
            mapping = {
                "auto": "auto",
                "VIETNAMESE": "VI",
                "ENGLISH": "EN-US",
                "JAPANESE": "JA",
                "CHINESE": "ZH",
                "KOREAN": "KO",
                "FRENCH": "FR",
                "GERMAN": "DE",
                "SPANISH": "ES",
                "RUSSIAN": "RU",
                "ITALIAN": "IT",
                "PORTUGUESE": "PT-PT",
                "THAI": "TH",
                "INDONESIAN": "ID",
                "HINDI": "HI",
                "VI": "VI",
                "EN": "EN-US",
                "JA": "JA",
                "ZH": "ZH",
                "KO": "KO"
            }
            # Handle case-insensitive and direct codes
            upper_lang = lang.upper()
            if upper_lang in mapping:
                return mapping[upper_lang]
            
            # If it's already a 2-letter code that looks valid for DeepL
            if len(lang) == 2:
                return upper_lang
            
            return lang # Fallback

        self.src_lang = map_to_deepl(src_lang)
        if self.src_lang == "auto":
            self.src_lang = None # DeepL uses None for auto-detection
            
        self.tgt_lang = map_to_deepl(tgt_lang)
        
        logger.info(f"DeepL: Selected Source: {self.src_lang}, Target: {self.tgt_lang}")

# DEEPL_AVAILABLE_LANGS moved to languages.py
