"""Smoke test: GGUF model loads and answers."""

from pathlib import Path

from llama_cpp import Llama

# Project root is two levels up from src/python.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"

if not MODEL_PATH.exists():
    raise SystemExit(f"Model not found: {MODEL_PATH}")

llm = Llama(
    model_path=str(MODEL_PATH),
    n_ctx=2048,        # context size
    n_threads=4,       # CPU cores
    verbose=False,
)

answer = llm.create_chat_completion(
    messages=[
        {"role": "user", "content": "What is 17 * 23? Answer step by step."}
    ],
    max_tokens=300,
)

print(answer["choices"][0]["message"]["content"])
