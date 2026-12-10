#!/bin/bash
# UroTriage Voice Relay launcher (port 8766 by default).
# All dependencies are already installed in the system Python 3.12,
# so no venv is used. LLM keys (if any) come from ~/.config/urotriage/env
# (mode 600, never committed).
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

if [ -f ~/.config/urotriage/env ]; then
    set -a
    # shellcheck disable=SC1090
    source ~/.config/urotriage/env
    set +a
fi

cd "$SCRIPT_DIR/src"
exec python3 -m uvicorn server:app --host 0.0.0.0 --port "${UROTRIAGE_PORT:-8766}"
