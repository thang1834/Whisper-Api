import os
import requests
import logging
from typing import List, Optional
import gradio as gr
from dotenv import load_dotenv

from modules.translation.translation_base import TranslationBase
from modules.translation.languages import DEEPL_AVAILABLE_LANGS
from modules.utils.paths import TRANSLATION_OUTPUT_DIR

load_dotenv()

logger = logging.getLogger("WhisperAPI")

class DeepLXInference(TranslationBase):
    def __init__(self,
                 output_dir: str = TRANSLATION_OUTPUT_DIR
                 ):
        super().__init__(
            model_dir="", 
            output_dir=output_dir
        )
        self.api_url = os.getenv("DEEPLX_API_URL", "http://localhost:1188/translate")
        self.api_token = os.getenv("DEEPLX_TOKEN", "")
        logger.info(f"DeepLX Initialized with URL: {self.api_url}")
        if self.api_token:
            logger.info("DeepLX: Using Authentication Token")

    def translate(self, text: str) -> str:
        if not text or text.strip() == "":
            return ""
        
        results = self.translate_batch([text])
        return results[0] if results else ""

    def translate_batch(self, texts: List[str]) -> List[str]:
        if not texts:
            return []
        
        # Group into larger chunks (Max 4500 chars to stay safe under 5000)
        MAX_CHARS = 4500
        text_chunks = []
        current_chunk = []
        current_chars = 0
        chunk_segment_counts = []
        
        for text in texts:
            if current_chars + len(text) + 2 > MAX_CHARS and current_chunk:
                text_chunks.append("\n\n".join(current_chunk))
                chunk_segment_counts.append(len(current_chunk))
                current_chunk = [text]
                current_chars = len(text)
            else:
                current_chunk.append(text)
                current_chars += len(text) + 2
        
        if current_chunk:
            text_chunks.append("\n\n".join(current_chunk))
            chunk_segment_counts.append(len(current_chunk))

        from concurrent.futures import ThreadPoolExecutor
        import time
        import random

        self.stop_batch = False

        def translate_chunk(chunk_text: str) -> List[str]:
            if self.stop_batch:
                return ["[Batch Stopped due to Rate Limit]"]

            try:
                # Small delay to keep it "natural"
                time.sleep(random.uniform(1.0, 2.0))
                
                payload = {
                    "text": chunk_text,
                    "source_lang": self.src_lang if self.src_lang else "auto",
                    "target_lang": self.tgt_lang
                }
                
                headers = {"Content-Type": "application/json"}
                if self.api_token:
                    headers["Authorization"] = f"Bearer {self.api_token}"

                response = requests.post(self.api_url, json=payload, headers=headers, timeout=20)
                
                if response.status_code == 429:
                    self.stop_batch = True
                    return ["[Rate Limit Blocked (429)]"]

                response.raise_for_status()
                data = response.json()
                
                if data.get("code") == 200:
                    translated_combined = data.get("data", "")
                    return translated_combined.split("\n\n")
                else:
                    msg = data.get("message", "Unknown DeepLX Error")
                    if "Too many requests" in msg or "429" in msg:
                        self.stop_batch = True
                    return [f"[DeepLX Error: {msg}]"]
            except Exception as e:
                err_msg = str(e)
                if "429" in err_msg or "Too many requests" in err_msg:
                    self.stop_batch = True
                return [f"[DeepLX Error: {err_msg}]"]

        # 1 worker is safest for free API
        with ThreadPoolExecutor(max_workers=1) as executor:
            chunk_results = list(executor.map(translate_chunk, text_chunks))
        
        final_results = []
        for i, translated_list in enumerate(chunk_results):
            expected_count = chunk_segment_counts[i]
            if len(translated_list) == expected_count:
                # Check for error markers
                if any(isinstance(s, str) and "[DeepLX Error" in s for s in translated_list):
                    msg = translated_list[0] if translated_list else "Unknown DeepLX Error"
                    raise Exception(f"DeepLX Translation failed: {msg}")
                final_results.extend(translated_list)
            else:
                # If mismatch, fill with error message to maintain index
                msg = translated_list[0] if translated_list else "Unknown Error"
                logger.error(f"DeepLX Chunk {i} failed: {msg}")
                raise Exception(f"DeepLX Translation failed: {msg}")
        
        return final_results

    def update_model(self,
                      src_lang: str,
                      tgt_lang: str,
                      progress: gr.Progress = gr.Progress()
                      ):
        # reuse same mapping as DeepL
        def map_to_deepl_code(lang: str) -> str:
            mapping = {
                "auto": "auto",
                "VIETNAMESE": "VI",
                "ENGLISH": "EN",
                "JAPANESE": "JA",
                "CHINESE": "ZH",
                "KOREAN": "KO",
                "FRENCH": "FR",
                "GERMAN": "DE",
                "SPANISH": "ES",
                "RUSSIAN": "RU",
                "ITALIAN": "IT",
                "PORTUGUESE": "PT",
                "THAI": "TH",
                "INDONESIAN": "ID",
                "HINDI": "HI",
                "VI": "VI",
                "EN": "EN",
                "JA": "JA",
                "ZH": "ZH",
                "KO": "KO"
            }
            upper_lang = lang.upper()
            return mapping.get(upper_lang, lang)

        self.src_lang = map_to_deepl_code(src_lang)
        if self.src_lang == "auto":
            self.src_lang = None
            
        self.tgt_lang = map_to_deepl_code(tgt_lang)
        logger.info(f"DeepLX: Selected Source: {self.src_lang}, Target: {self.tgt_lang}")
