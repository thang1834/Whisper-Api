import asyncio
import websockets
import requests
import json
import time
import os

API_URL = "http://localhost:8008"
WS_URL = "ws://localhost:8008/ws/test_request"
AUDIO_FILE = "test_audio.wav"

async def listen_progress():
    async with websockets.connect(WS_URL) as websocket:
        print(f"Connected to {WS_URL}")
        try:
            while True:
                message = await websocket.recv()
                data = json.loads(message)
                print(f"Progress: {data['progress']}% - {data['desc']}")
                if data['progress'] == 100:
                    break
        except Exception as e:
            print(f"WS Exception: {e}")

def trigger_transcription():
    time.sleep(2) # Wait for WS to connect
    print("Triggering transcription...")
    files = {'file': open(AUDIO_FILE, 'rb')}
    data = {'request_id': 'test_request', 'model_size': 'tiny'}
    response = requests.post(f"{API_URL}/transcribe", files=files, data=data)
    print(f"API Response: {response.status_code}")

async def main():
    # Create dummy audio if not exists
    if not os.path.exists(AUDIO_FILE):
        import wave
        with wave.open(AUDIO_FILE, 'w') as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(44100)
            f.writeframes(b'\x00\x00' * 44100 * 2) # 2 seconds of silence

    # Run listener and trigger
    await asyncio.gather(
        listen_progress(),
        asyncio.to_thread(trigger_transcription)
    )

if __name__ == "__main__":
    asyncio.run(main())
