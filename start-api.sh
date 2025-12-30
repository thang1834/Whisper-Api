#!/bin/bash
VENV_DIR="$(dirname "$0")/venv"
PYTHON="$VENV_DIR/bin/python"

if [ ! -d "$VENV_DIR" ]; then
    PYTHON="python"
fi

"$PYTHON" api_server.py "$@"
