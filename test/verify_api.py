import requests
import os
import argparse
import sys
import threading
import time
import subprocess

# Simple script to test the API

def start_server():
    print("Starting server...")
    subprocess.run([sys.executable, "api_server.py", "--port", "8001"], check=True)

def test_transcription(file_path):
    url = "http://localhost:8000/transcribe"
    
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"Sending {file_path} to {url}...")
    
    with open(file_path, 'rb') as f:
        files = {'file': f}
        data = {
            'model_size': 'tiny', # Use tiny for fast test
            "response_format": "json",
            #"compute_type": "int8" # Uncomment to force int8 if float16 fails on CPU
        }
        
        try:
            response = requests.post(url, files=files, data=data)
            response.raise_for_status()
            print("Response status code:", response.status_code)
            print("Response JSON keys:", response.json().keys())
            if "segments" in response.json():
                print("Transcription successful!")
                print("First segment:", response.json()['segments'][0]['text'] if response.json()['segments'] else "No text")
            else:
                print(json.dumps(response.json(), indent=2))
                
        except requests.exceptions.RequestException as e:
            print(f"Error during request: {e}")
            if e.response is not None:
                 print(f"Server response: {e.response.text}")
        except Exception as e:
            print(f"Error during request: {e}")

if __name__ == "__main__":
    # Note: This requires the server to be running.
    # Since I cannot easily run background process and keep it alive in one go, 
    # I will rely on manual instructions or separate calls.
    # For now, this script assumes server is running on 8001.
    
    parser = argparse.ArgumentParser()
    parser.add_argument("file_path", help="Path to audio file")
    args = parser.parse_args()
    
    test_transcription(args.file_path)
