import os
import logging
from typing import List, Optional
import gradio as gr
from PyDeepLX import PyDeepLX
from concurrent.futures import ThreadPoolExecutor

from modules.translation.translation_base import TranslationBase
from modules.translation.languages import DEEPL_AVAILABLE_LANGS
from modules.utils.paths import TRANSLATION_OUTPUT_DIR

logger = logging.getLogger("WhisperAPI")

class PyDeepLXInference(TranslationBase):
    def __init__(self,
                 output_dir: str = TRANSLATION_OUTPUT_DIR
                 ):
        super().__init__(
            model_dir="", 
            output_dir=output_dir
        )
        logger.info("PyDeepLX Initialized (No server required)")

    def translate(self, text: str) -> str:
        if not text or text.strip() == "":
            return ""
        
        try:
            # PyDeepLX.translate(text, sourceLang, targetLang, numberAlternative, printResult, proxies)
            result = PyDeepLX.translate(
                text=text,
                sourceLang=self.src_lang if self.src_lang else "auto",
                targetLang=self.tgt_lang,
                printResult=False
            )
            return result
        except Exception as e:
            logger.error(f"PyDeepLX Translation Error: {e}")
            return f"[PyDeepLX Error: {e}]"

    def translate_batch(self, texts: List[str]) -> List[str]:
        if not texts:
            return []
        
        # Max 4500 chars to stay safe under 5000
        MAX_CHARS = 4500
        text_chunks = []
        current_chunk = []
        current_chars = 0
        
        chunk_segment_counts = []
        
        for text in texts:
            if current_chars + len(text) + 1 > MAX_CHARS and current_chunk:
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
        
        self.stop_batch = False # Flag to stop if we get 429

        def translate_chunk(chunk_text: str) -> List[str]:
            if self.stop_batch:
                return ["[Batch Stopped due to Rate Limit]"]
                
            try:
                # Conservative delay
                time.sleep(random.uniform(2.0, 4.0))
                
                result = PyDeepLX.translate(
                    text=chunk_text,
                    sourceLang=self.src_lang if self.src_lang else "auto",
                    targetLang=self.tgt_lang,
                    printResult=False
                )
                
                if "Too many requests" in result or "429" in result:
                    self.stop_batch = True
                    return ["[Rate Limit Blocked]"]

                translated_segments = result.split("\n\n")
                return translated_segments
            except Exception as e:
                err_msg = str(e)
                if "429" in err_msg or "Too many requests" in err_msg:
                    self.stop_batch = True
                return [f"[Error: {err_msg}]"]

        # Using only 1 worker to be as safe as possible with free version
        with ThreadPoolExecutor(max_workers=1) as executor:
            chunk_results = list(executor.map(translate_chunk, text_chunks))
        
        final_results = []
        for i, translated_list in enumerate(chunk_results):
            expected_count = chunk_segment_counts[i]
            
            if len(translated_list) == expected_count:
                # Check if the content is an error message
                if any(isinstance(s, str) and ("[Error" in s or "[PyDeepLX Error" in s) for s in translated_list):
                    msg = translated_list[0] if translated_list else "Unknown Translation Error"
                    raise Exception(f"Translation failed after multiple retries: {msg}")
                final_results.extend(translated_list)
            else:
                msg = translated_list[0] if translated_list else "Unknown Error"
                logger.error(f"Chunk {i} failed or count mismatch: {msg}")
                raise Exception(f"Translation failed: {msg}")
        
        return final_results

    def update_model(self,
                      src_lang: str,
                      tgt_lang: str,
                      progress: gr.Progress = gr.Progress()
                      ):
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
        logger.info(f"PyDeepLX: Selected Source: {self.src_lang}, Target: {self.tgt_lang}")
