import os
import sys

# Thêm đường dẫn gốc vào sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.translation.pydeeplx_inference import PyDeepLXInference

def test_pydeeplx():
    print("--- Đang khởi tạo PyDeepLX (Không cần server) ---")
    pydeeplx_inf = PyDeepLXInference()
    
    test_text = "Integrating artificial intelligence into daily tasks can significantly boost productivity."
    
    print(f"\nGốc: {test_text}")
    print("Đang dịch sang tiếng Việt...")
    
    # Cấu hình ngôn ngữ
    pydeeplx_inf.update_model(model_size="", src_lang="auto", tgt_lang="VI")
    
    # Dịch thử nghiệm
    translated = pydeeplx_inf.translate(test_text)
    print(f"Dịch: {translated}")
    
    if "Error" in translated:
        print("\nX Thất bại: Có lỗi xảy ra.")
    else:
        print("\nV Thành công: PyDeepLX hoạt động tốt!")

if __name__ == "__main__":
    test_pydeeplx()
