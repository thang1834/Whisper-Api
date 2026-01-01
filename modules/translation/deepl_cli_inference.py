import os
import asyncio
import logging
import random
import time
from typing import List, Optional
import gradio as gr
from playwright.async_api import async_playwright

from modules.translation.translation_base import TranslationBase
from modules.utils.paths import TRANSLATION_OUTPUT_DIR

logger = logging.getLogger("WhisperAPI")

class DeepLCLIInference(TranslationBase):
    def __init__(self,
                 output_dir: str = TRANSLATION_OUTPUT_DIR
                 ):
        super().__init__(
            model_dir="", 
            output_dir=output_dir
        )
        self.timeout = 60000 
        logger.info("Custom DeepL-CLI (Playwright) Initialized")

    async def __translate_with_browser(self, texts: List[str], src_lang: str, tgt_lang: str) -> List[str]:
        """Core logic using Playwright directly to translate a list of chunks."""
        results = []
        # Use a unique delimiter that DeepL is unlikely to mess up
        DELIMITER = "\n\n[ --- ]\n\n"
        
        async with async_playwright() as p:
            # Launch browser with slightly more human-like properties
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                viewport={'width': 1280, 'height': 800},
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
            page = await context.new_page()
            page.set_default_timeout(self.timeout)

            # Define robust selectors
            # Source box (where we type)
            source_box_sel = 'div[aria-labelledby="translation-source-heading"] [contenteditable="true"]'
            # Target box (where results appear) - d-textarea is the modern Web Component
            target_box_sel = 'd-textarea[aria-labelledby="translation-target-heading"]'

            try:
                # Go to DeepL with specific language hash
                url = f"https://www.deepl.com/en/translator#{src_lang}/{tgt_lang}/"
                logger.info(f"Opening DeepL: {url}")
                await page.goto(url, wait_until="domcontentloaded")

                # Handle initial overlays (Cookie banner, etc.)
                try:
                    # Look for any button that looks like a "Close" or "Accept" for a banner
                    banners = page.locator("button[data-testid='cookie-banner-close-button'], button:has-text('Accept'), button:has-text('Close')")
                    if await banners.first.is_visible():
                        await banners.first.click()
                        await asyncio.sleep(0.5)
                except:
                    pass

                last_translated_text = ""

                for i, text in enumerate(texts):
                    logger.info(f"Translating Chunk {i+1}/{len(texts)}...")
                    
                    # 1. Ensure source box is ready
                    await page.wait_for_selector(source_box_sel, state="visible", timeout=10000)
                    source_box = page.locator(source_box_sel).first
                    
                    # 2. Clear previous content aggressively
                    await source_box.click()
                    await page.keyboard.press("Control+A")
                    await page.keyboard.press("Backspace")
                    await asyncio.sleep(0.5)
                    
                    # 3. Paste new text
                    # We use fill() but sometimes Type() is more reliable for triggering listeners
                    await source_box.fill(text)
                    
                    # 4. Wait for translation to finish
                    # Strategy: Wait until the target text is NOT empty, NOT "...", AND DIFFERENT from last chunk
                    target_box = page.locator(target_box_sel).first
                    
                    start_time = time.time()
                    translated = ""
                    while True:
                        # Try getting value first (standard for d-textarea), then inner_text
                        translated = await target_box.get_attribute("value")
                        if not translated:
                            translated = await target_box.inner_text()
                        
                        # Clean up the result for comparison
                        clean_translated = translated.strip() if translated else ""
                        
                        # Conditions to consider translation "done":
                        # - Not empty
                        # - Doesn't end with "..." (DeepL loading indicator)
                        # - Different from the previous chunk's final result (prevents stale results)
                        if clean_translated and not clean_translated.endswith("...") and clean_translated != last_translated_text.strip():
                            break
                        
                        if time.time() - start_time > 45: # Max wait per chunk
                            logger.warning(f"Timeout or stale result for chunk {i+1}. Current text length: {len(clean_translated)}")
                            break
                        await asyncio.sleep(1.5)

                    # 5. Capture final result
                    results.append(translated if translated else f"[Translation Timeout for Chunk {i+1}]")
                    last_translated_text = translated if translated else ""
                    
                    # Random delay between chunks to avoid rate limiting
                    if i < len(texts) - 1:
                        await asyncio.sleep(random.uniform(2.0, 4.0))

            except Exception as e:
                logger.error(f"Browser Interaction Error: {e}")
                while len(results) < len(texts):
                    results.append(f"[DeepL-CLI Error: {str(e)}]")
            finally:
                await browser.close()
        
        return results

    def translate(self, text: str) -> str:
        if not text or text.strip() == "":
            return ""
        
        src = self.src_lang if self.src_lang and self.src_lang != "auto" else "en"
        tgt = self.tgt_lang if self.tgt_lang else "vi"
        
        results = asyncio.run(self.__translate_with_browser([text], src, tgt))
        return results[0] if results else ""

    def translate_batch(self, texts: List[str]) -> List[str]:
        if not texts:
            return []
        
        # Lowering char limit slightly for better stability
        MAX_CHARS = 1000
        # Using a distinctive delimiter
        DELIMITER = "\n\n[ --- ]\n\n"
        
        text_chunks = []
        current_chunk = []
        current_chars = 0
        chunk_segment_counts = []
        
        for text in texts:
            # We add room for the delimiter
            if current_chars + len(text) + len(DELIMITER) > MAX_CHARS and current_chunk:
                text_chunks.append(DELIMITER.join(current_chunk))
                chunk_segment_counts.append(len(current_chunk))
                current_chunk = [text]
                current_chars = len(text)
            else:
                current_chunk.append(text)
                current_chars += len(text) + len(DELIMITER)
        
        if current_chunk:
            text_chunks.append(DELIMITER.join(current_chunk))
            chunk_segment_counts.append(len(current_chunk))

        logger.info(f"DeepL-CLI (Custom): Translating {len(texts)} segments in {len(text_chunks)} browser steps...")

        src = self.src_lang if self.src_lang and self.src_lang != "auto" else "en"
        tgt = self.tgt_lang if self.tgt_lang else "vi"
        
        translated_chunks = asyncio.run(self.__translate_with_browser(text_chunks, src, tgt))
        
        final_results = []
        for i, translated_chunk in enumerate(translated_chunks):
            expected_count = chunk_segment_counts[i]
            
            # Split by our custom delimiter, escaping for regex or just using split string
            # We try to be flexible with the split in case DeepL tweaks spaces
            translated_list = [s.strip() for s in translated_chunk.split("[ --- ]") if s.strip()]
            
            if len(translated_list) != expected_count:
                logger.warning(f"DeepL-CLI: Mismatch in chunk {i+1}. Expected {expected_count}, got {len(translated_list)}.")
                # Falling back to newline splitting if custom delimiter was lost/translated
                if len(translated_list) < expected_count:
                    # Try splitting by triple newline or double newline
                    alt_list = [s.strip() for s in translated_chunk.split("\n\n") if s.strip()]
                    if len(alt_list) == expected_count:
                        translated_list = alt_list
                        logger.info(f"DeepL-CLI: Recovered chunk {i+1} using newline splitting.")
                
                # Still mismatch? Pad with errors
                while len(translated_list) < expected_count:
                    translated_list.append("[Translation Error: Sync Mismatch]")
                translated_list = translated_list[:expected_count]
                
            final_results.extend(translated_list)
            
        return final_results

    def update_model(self,
                      src_lang: str,
                      tgt_lang: str,
                      progress: gr.Progress = gr.Progress()
                      ):
        def map_to_deepl_code(lang: str) -> str:
            mapping = {
                "auto": "auto",
                "VIETNAMESE": "vi",
                "ENGLISH": "en-us",
                "JAPANESE": "ja",
                "CHINESE": "zh",
                "KOREAN": "ko",
                "FRENCH": "fr",
                "GERMAN": "de",
                "SPANISH": "es",
                "RUSSIAN": "ru",
                "ITALIAN": "it",
                "PORTUGUESE": "pt-pt",
                "THAI": "th",
                "INDONESIAN": "id",
                "HINDI": "hi",
                "VI": "vi",
                "EN": "en-us",
                "JA": "ja",
                "ZH": "zh",
                "KO": "ko"
            }
            return mapping.get(lang.upper(), lang.lower())

        self.src_lang = map_to_deepl_code(src_lang)
        self.tgt_lang = map_to_deepl_code(tgt_lang)
        logger.info(f"DeepL-CLI (Custom): Languages set to {self.src_lang} -> {self.tgt_lang}")
