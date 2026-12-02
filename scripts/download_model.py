"""Download the local LLM (Qwen2.5-1.5B-Instruct, Q4_K_M GGUF, ~1.1 GB) into models/.

    python scripts/download_model.py
"""

from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "models"
    out.mkdir(exist_ok=True)
    print(hf_hub_download(REPO, FILE, local_dir=out))
