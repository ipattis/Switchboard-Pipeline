#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${OMLX_PYTHON:-/opt/homebrew/opt/omlx/libexec/bin/python3.11}"
RIDGE=release/Inkling-2-Mini-Switchboard-Ridge
"$PY" followup.py --build
"$PY" challenge.py
if [ ! -d "$RIDGE" ]; then "$PY" export.py --ridge; fi
"$PY" verify.py "$RIDGE" > runs/ridge_weights.json
"$PY" -u extract.py ink test extra challenge --path "$RIDGE" --name ridge_export >runs/ridge_export.log 2>&1
"$PY" -u extract.py ink extra challenge --path release/Inkling-2-Mini-Switchboard --name release >runs/lora_extra.log 2>&1
"$PY" -u extract.py ink extra challenge >runs/ink_extra.log 2>&1
"$PY" followup.py
"$PY" evaluate.py
"$PY" training_view.py
