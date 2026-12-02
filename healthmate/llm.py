"""Local LLM backend.

The default model is Qwen2.5-1.5B-Instruct (Q4_K_M GGUF, ~1.1 GB) run on the
CPU through llama.cpp, so the Docker image needs no API key and no GPU.
JSON-schema constrained decoding (llama.cpp grammars) is used for the
grounded outputs: the schema forces every claim to carry a list of evidence
ids drawn from the pack, so the model cannot produce an uncited claim.

Environment variables:
    HEALTHMATE_MODEL_PATH   path to the GGUF file
    HEALTHMATE_THREADS      CPU threads for llama.cpp (default: all cores)
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from .store import ROOT

DEFAULT_MODEL = ROOT / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"


class LocalLLM:
    def __init__(self, model_path: str | Path | None = None, n_ctx: int = 4096, seed: int = 0):
        from llama_cpp import Llama

        path = Path(model_path or os.environ.get("HEALTHMATE_MODEL_PATH", DEFAULT_MODEL))
        if not path.exists():
            raise FileNotFoundError(
                f"LLM weights not found at {path}. Run `python scripts/download_model.py`."
            )
        threads = int(os.environ.get("HEALTHMATE_THREADS", os.cpu_count() or 2))
        self.name = path.name
        self._llm = Llama(model_path=str(path), n_ctx=n_ctx, n_threads=threads, seed=seed, verbose=False)
        self._lock = threading.Lock()  # llama.cpp contexts are not thread-safe

    def chat(self, system: str, user: str, *, max_tokens: int = 400, temperature: float = 0.2,
             schema: dict | None = None) -> str:
        kwargs = {}
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object", "schema": schema}
        with self._lock:
            r = self._llm.create_chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=temperature, max_tokens=max_tokens, seed=0, **kwargs,
            )
        return r["choices"][0]["message"]["content"]

    def chat_json(self, system: str, user: str, schema: dict, **kw) -> dict:
        text = self.chat(system, user, schema=schema, **kw)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Truncated by max_tokens: keep whatever complete claims were produced.
            cut = text.rfind("}")
            while cut > 0:
                try:
                    return json.loads(text[: cut + 1] + "]}")
                except json.JSONDecodeError:
                    cut = text.rfind("}", 0, cut)
            return {"claims": []}


_shared: LocalLLM | None = None


def get_llm() -> LocalLLM:
    global _shared
    if _shared is None:
        _shared = LocalLLM()
    return _shared
