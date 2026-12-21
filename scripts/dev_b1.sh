#!/bin/sh
# Dev-set B1 runs, all snippets (k = all). Prompt-version comparison then all models.
set -e
python -m src.generate --split dev --model qwen2.5:7b --run dev_b1_qwen_v1 --prompt v1
python -m src.generate --split dev --model qwen2.5:7b --run dev_b1_qwen_v2 --prompt v2
python -m src.generate --split dev --model llama3.1:8b --run dev_b1_llama_v2 --prompt v2
ollama list | grep -q mistral && python -m src.generate --split dev --model mistral:7b --run dev_b1_mistral_v2 --prompt v2
