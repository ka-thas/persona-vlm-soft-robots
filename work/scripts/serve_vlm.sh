#!/bin/sh
# Start the local VLM server for one model on llama.cpp b11574, http://127.0.0.1:8080. Extra arguments go to `llama serve`.
#   scripts/serve_vlm.sh gemma-3-12b
# Install llama.cpp with: curl -LsSf https://llama.app/install.sh | LLAMA_VERSION=b11574 sh
# Models live in ~/models/<hf repo>/ (4-bit Q4_K_M weights + vision projector; hashes in thesis-notes/Model files.md).
M=~/models
case "$1" in
  gemma-3-12b)  W=lmstudio-community/gemma-3-12b-it-GGUF/gemma-3-12b-it-Q4_K_M.gguf
                P=lmstudio-community/gemma-3-12b-it-GGUF/mmproj-model-f16.gguf ;;
  gemma-4-12b)  W=unsloth/gemma-4-12b-it-GGUF/gemma-4-12b-it-Q4_K_M.gguf
                P=unsloth/gemma-4-12b-it-GGUF/mmproj-F16.gguf ;;
  gemma-4-31b)  W=unsloth/gemma-4-31B-it-GGUF/gemma-4-31B-it-Q4_K_M.gguf
                P=unsloth/gemma-4-31B-it-GGUF/mmproj-F16.gguf ;;
  qwen3-vl-8b)  W=Qwen/Qwen3-VL-8B-Instruct-GGUF/Qwen3VL-8B-Instruct-Q4_K_M.gguf
                P=Qwen/Qwen3-VL-8B-Instruct-GGUF/mmproj-Qwen3VL-8B-Instruct-F16.gguf ;;
  ministral-3-14b) W=mistralai/Ministral-3-14B-Instruct-2512-GGUF/Ministral-3-14B-Instruct-2512-Q4_K_M.gguf
                P=mistralai/Ministral-3-14B-Instruct-2512-GGUF/Ministral-3-14B-Instruct-2512-BF16-mmproj.gguf ;;
  *) echo "usage: $0 {gemma-3-12b|gemma-4-12b|gemma-4-31b|qwen3-vl-8b|ministral-3-14b} [llama serve args]" >&2; exit 1 ;;
esac
shift
exec ~/.local/bin/llama serve -m $M/$W --mmproj $M/$P -ngl 99 -c 8192 -np 1 --host 127.0.0.1 --port 8080 "$@"
