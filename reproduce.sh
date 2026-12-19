#!/bin/bash
# From a clean project copy on the Mac with oMLX installed.
set -euo pipefail
cd "$(dirname "$0")"
PY="${OMLX_PYTHON:-/opt/homebrew/opt/omlx/libexec/bin/python3.11}"
if [ -e release/Inkling-2-Mini-Switchboard ]; then
  echo 'A release already exists. Reproduce in a fresh project copy to protect it.' >&2
  exit 1
fi
mkdir -p runs data models
"$PY" download.py
if [ ! -s data/massive.tar.gz ]; then
  curl -fsSL --retry 4 https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz -o data/massive.tar.gz
fi
"$PY" dataset.py
"$PY" anchors.py
"$PY" test_fusion.py
"$PY" extract.py ink dev anchor train
"$PY" extract.py gem dev train
"$PY" fit.py
"$PY" export.py
"$PY" extract.py ink test
"$PY" extract.py ink test --detailed
"$PY" extract.py gem test
"$PY" extract.py ink test --path release/Inkling-2-Mini-Switchboard --name release
"$PY" evaluate.py
"$PY" -m unittest -v test_pipeline.py
./followup.sh
"$PY" -m unittest -v test_pipeline.py
