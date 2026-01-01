import logging
import sys
import os

# Set up logging to see what's happening
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("WhisperAPI")

# Add current dir to path
sys.path.append(os.getcwd())

from modules.translation.deepl_cli_inference import DeepLCLIInference

def test_custom_deepl():
    engine = DeepLCLIInference()
    engine.update_model(src_lang="zh", tgt_lang="vi")
    
    test_texts = [
        "你好，这是一个测试。",
        "浏览器翻译现在应该更快更稳定了。"
    ]
    
    print("\n--- Testing Single Translation ---")
    result = engine.translate(test_texts[0])
    print(f"Result: {result}")
    
    print("\n--- Testing Batch Translation ---")
    results = engine.translate_batch(test_texts)
    for i, res in enumerate(results):
        print(f"Segment {i+1}: {res}")

if __name__ == "__main__":
    test_custom_deepl()
