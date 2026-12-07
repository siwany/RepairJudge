#!/bin/bash
# Output: outputs/repair/matches_dialogue.json and matches_gold.json
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
VLLM="$HOME/scratch/vllm-env/bin/vllm"
PY="$HOME/scratch/vllm-env/bin/python"
PORT=8000
export HF_HOME="$HOME/scratch/hf_cache"
export VLLM_CACHE_ROOT="$HOME/scratch/cache/vllm"
export TRITON_CACHE_DIR="$HOME/scratch/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$HOME/scratch/cache/inductor"
export LOCAL_API_URL="http://localhost:${PORT}/v1/chat/completions"

cd "$REPO/code"

for COND in dialogue gold; do
  FLAG=""; [ "$COND" = gold ] && FLAG="--gold"
  for entry in \
    "meta-llama/Llama-3.1-8B-Instruct llama3.1:8b llama3.1-8b" \
    "meta-llama/Llama-3.2-3B-Instruct llama3.2:3b llama3.2-3b" \
    "google/gemma-3-4b-it gemma3:4b gemma3-4b" \
    "mistralai/Mistral-7B-Instruct-v0.3 mistral:7b mistral-7b" \
    "Qwen/Qwen2.5-7B-Instruct qwen2.5:7b qwen2.5-7b"; do
    read -r HF TAG NAME <<< "$entry"

    "$VLLM" serve "$HF" --served-model-name "$TAG" --port "$PORT" --max-model-len 16384 \
      > "$HOME/scratch/vllm_${NAME}_${COND}.log" 2>&1 &
    VPID=$!

    # Stop if the server exits before becoming healthy, instead of waiting forever.
    until curl -s "localhost:${PORT}/health" > /dev/null; do
      if ! kill -0 "$VPID" 2>/dev/null; then
        echo "vLLM for $NAME exited early; see ~/scratch/vllm_${NAME}_${COND}.log" >&2
        exit 1
      fi
      sleep 10
    done

    "$PY" matches.py --judges "$NAME" --resume $FLAG --max-tokens 4096 \
      --matches-out "$REPO/outputs/repair/matches_${COND}.json" \
      --metrics-out "$HOME/scratch/judge_metrics_${COND}_${NAME}.json"

    kill "$VPID" 2>/dev/null || true
    wait "$VPID" 2>/dev/null || true
    sleep 15
  done
done