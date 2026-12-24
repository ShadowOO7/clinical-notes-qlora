#!/bin/bash
set -euo pipefail
L=run/llama.cpp
if [ ! -d "$L" ]; then git clone --depth 1 -b b6500 https://github.com/ggml-org/llama.cpp "$L"; fi
cmake -S "$L" -B "$L/build" -DLLAMA_CURL=OFF
cmake --build "$L/build" --target llama-quantize llama-server -j2 >run/build.log
python -m pip install mistral-common==1.8.4 sentencepiece tiktoken
python "$L/convert_hf_to_gguf.py" run/merged --outtype f16 --outfile run/model.gguf
"$L/build/bin/llama-quantize" run/model.gguf run/notes.gguf Q4_K_M 2>run/quantize.log
"$L/build/bin/llama-server" -m run/notes.gguf --host 127.0.0.1 --port 18081 -c 4096 >run/server.log 2>&1 &
pid=$!
trap 'kill "$pid" || true' EXIT
for i in {1..120}; do
  kill -0 "$pid"
  if curl -fsS http://127.0.0.1:18081/health; then break; fi
  sleep 1
done
python demo.py | tee run/demo.txt
