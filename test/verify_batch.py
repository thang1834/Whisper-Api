import asyncio
import websockets
import requests
import json
import time

API_URL = "http://localhost:8009"
WS_URL = "ws://localhost:8009/ws/batch_test"

async def listen_progress():
    try:
        async with websockets.connect(WS_URL) as websocket:
            print(f"Connected to {WS_URL}")
            while True:
                try:
                    message = await websocket.recv()
                    data = json.loads(message)
                    file_info = f"[{data.get('file_index', '?')}/{data.get('total_files', '?')}] {data.get('current_file', '...')}"
                    print(f"Progress {file_info}: {data['progress']}% - {data['desc']}")
                    if data['desc'] == "Batch Processing Finished.":
                        break
                except websockets.ConnectionClosed:
                    break
    except Exception as e:
        print(f"WS Error: {e}")

def trigger_batch():
    time.sleep(3)
    print("Triggering batch transcription...")
    data = {
        'request_id': 'batch_test',
        'model_size': 'tiny',
        'folder_path': 'inputs'
    }
    response = requests.post(f"{API_URL}/transcribe/folder", data=data)
    print(f"API Response: {response.status_code}")
    print(response.json())

async def main():
    await asyncio.gather(
        listen_progress(),
        asyncio.to_thread(trigger_batch)
    )

if __name__ == "__main__":
    asyncio.run(main())
