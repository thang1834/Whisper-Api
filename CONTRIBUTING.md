# Contributing to Whisper API Server 🤝

Thank you for considering contributing to Whisper API Server! We welcome all types of contributions, from bug reports and feature requests to code changes and documentation improvements.

## 🚀 How to Contribute

### 1. Reporting Bugs
- Use the GitHub Issue tracker to report bugs.
- Provide as much detail as possible: steps to reproduce, OS, hardware (CPU/GPU), and logs.

### 2. Suggesting Features
- Open an Issue with the prefix `[Feature Request]`.
- Describe the use case and why this feature would be valuable to others.

### 3. Submitting Code Changes
- Fork the repository.
- Create a new branch for your feature or fix.
- Ensure your code follows the existing style (PEP 8 for Python).
- Submit a Pull Request with a clear description of your changes.

## 🛠️ Development Setup

1. **Environment**: Python 3.11 is required.
2. **Dependencies**: Install via `pip install -r requirements.txt`.
3. **Playwright**: If using `deepl_cli`, run `playwright install chromium`. 
4. **Running**: Use `python api_server.py` to start the development server.
4. **Testing**: We have several scripts in the `test/` folder (e.g., `verify_api.py`, `verify_ws.py`) to help you validate your changes.
5. **Linting**: We recommend using `ruff` or `flake8` for linting.

## 🏗️ Project Structure

- `api_server.py`: Main entry point (FastAPI).
- `modules/whisper`: Whisper engine implementations.
- `modules/translation`: DeepL/DeepLX translation logic.
- `modules/uvr`: Background music separation.
- `modules/vad`: Voice Activity Detection.
- `modules/diarize`: Speaker diarization.

## 📜 Code of Conduct
Please be respectful and professional in all your interactions within this project's community.

---
**Happy Coding!** 🚀
