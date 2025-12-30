import requests
import json
import os
from dotenv import load_dotenv

load_dotenv()

API_URL = "http://localhost:8000"

def test_text_translation():
    print("\n--- Testing Text Translation (English -> Vietnamese) ---")
    url = f"{API_URL}/translate"
    
    # Use PyDeepLX as default for testing if no API Key provided
    data = {
        "text": "Hello, nice to meet you. This is a professional Whisper API test.",
        "src_lang": "AUTO",
        "tgt_lang": "VIETNAMESE"
    }
    
    try:
        response = requests.post(url, data=data)
        if response.status_code == 200:
            result = response.json()
            print(f"Original: {data['text']}")
            print(f"Translated: {result.get('translated_text')}")
        else:
            print(f"Error: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"Request failed: {e}")

if __name__ == "__main__":
    test_text_translation()
