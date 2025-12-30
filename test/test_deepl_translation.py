import os
import sys
from dotenv import load_dotenv

# Thêm đường dẫn gốc của project vào sys.path để import được các module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.translation.deepl_inference import DeepLInference

def test_deepl_translation():
    load_dotenv()
    
    api_key = os.getenv("DEEPL_API_KEY") or os.getenv("DEEPL_AUTH_KEY")
    if not api_key:
        print("X ERROR: DEEPL_API_KEY không được tìm thấy trong file .env")
        return

    print(f"--- Đang khởi tạo DeepL Inference ---")
    deepl_inf = DeepLInference()
    
    if not deepl_inf.translator:
        print("X ERROR: Không thể khởi tạo DeepL translator. Vui lòng kiểm tra API Key và Server URL.")
        return

    # Kiểm tra dịch văn bản đơn giản
    print("\n--- Kiểm tra dịch văn bản đơn giản ---")
    test_text = "Hello, how are you today?"
    deepl_inf.update_model(model_size="", src_lang="auto", tgt_lang="VI")
    translated = deepl_inf.translate(test_text)
    print(f"Gốc: {test_text}")
    print(f"Dịch: {translated}")

    if "Error" in translated:
        print("X Thất bại: Có lỗi trong quá trình dịch.")
    else:
        print("V Thành công: Dịch văn bản hoạt động tốt.")

    # Kiểm tra hỗ trợ ngôn ngữ
    from modules.translation.deepl_inference import DEEPL_AVAILABLE_LANGS
    print(f"\nSố lượng ngôn ngữ hỗ trợ: {len(DEEPL_AVAILABLE_LANGS)}")
    print(f"Ví dụ: Vietnamese -> {DEEPL_AVAILABLE_LANGS['Vietnamese']}")

if __name__ == "__main__":
    test_deepl_translation()
