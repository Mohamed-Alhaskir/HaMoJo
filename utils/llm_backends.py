"""
utils/llm_backends.py
---------------------
Thin backend abstraction used by LLMAnalysisStage.
Supports llama_cpp and vllm backends.
"""

from __future__ import annotations

import logging
import os


class LLMBackend:
    """Abstract base for LLM backends.

    After every successful ``generate()`` call, implementations populate
    ``self.last_usage`` with whatever token-count info the backend exposes
    (``prompt_tokens``, ``completion_tokens``, ``total_tokens``). This is a
    side-channel for telemetry capture by the scorer; the return value of
    ``generate()`` itself stays the raw text string for backward compatibility.
    """

    last_usage: dict

    def __init__(self):
        self.last_usage = {}

    def generate(self, prompt: str, cfg: dict) -> str:
        raise NotImplementedError

    def count_tokens(self, text: str) -> int | None:
        """Token count for ``text`` using the backend's tokenizer, or None if unavailable."""
        return None


class LlamaCppBackend(LLMBackend):
    def __init__(self, cfg: dict, logger_instance: logging.Logger | None = None):
        super().__init__()
        self.logger = logger_instance or logging.getLogger(__name__)
        self._model = None
        self._cfg = cfg

    def _load(self, cfg: dict) -> None:
        if self._model is not None:
            return
        try:
            from llama_cpp import Llama
        except ImportError:
            self.logger.error(
                "llama-cpp-python not installed. "
                "Install with: pip install llama-cpp-python"
            )
            raise

        model_path = cfg["model_path"]
        self.logger.info(f"Loading llama model: {model_path}")

        requested_ctx  = cfg.get("context_length", 8192)
        n_gpu_layers   = cfg.get("n_gpu_layers", -1)
        # Seed precedence: HAMOJO_LLM_SEED_OVERRIDE env var > cfg["seed"] > 42.
        # The override lets run_determinism_runs.py vary the seed across the
        # Block-2 determinism runs of the sampling cells without mutating the
        # config (which is hashed by the freeze manifest).
        seed_override = os.environ.get("HAMOJO_LLM_SEED_OVERRIDE")
        if seed_override is not None:
            try:
                seed = int(seed_override)
                self.logger.info(
                    f"LLM seed overridden by HAMOJO_LLM_SEED_OVERRIDE: "
                    f"{seed} (cfg seed was {cfg.get('seed', 42)})"
                )
            except ValueError:
                self.logger.warning(
                    f"HAMOJO_LLM_SEED_OVERRIDE={seed_override!r} is not an "
                    f"integer — ignoring, using cfg seed."
                )
                seed = cfg.get("seed", 42)
        else:
            seed = cfg.get("seed", 42)

        # Build kwargs — only add type_k/type_v/flash_attn if explicitly set
        # in config, so we don't break older llama-cpp-python versions that
        # take integer enums or don't support these params at all.
        extra = {}
        if "type_k" in cfg:
            extra["type_k"] = cfg["type_k"]
        if "type_v" in cfg:
            extra["type_v"] = cfg["type_v"]
        if "flash_attn" in cfg:
            extra["flash_attn"] = cfg["flash_attn"]

        # Try flash_attn=True first (saves ~10-15% VRAM) if not already set
        if "flash_attn" not in extra:
            extra_with_flash = dict(extra, flash_attn=True)
        else:
            extra_with_flash = extra

        # Fallback ladder: (n_ctx, n_gpu_layers, extra_kwargs)
        # Start with flash attn; if that param isn't supported, drop it.
        attempts = [
            (requested_ctx, n_gpu_layers,  extra_with_flash),
            (requested_ctx, n_gpu_layers,  extra),            # without flash_attn
            (32768,         n_gpu_layers,  extra),
            (16384,         n_gpu_layers,  extra),
            (8192,          n_gpu_layers,  extra),
            (8192,          75,            extra),            # partial GPU offload
            (4096,          75,            {}),               # bare minimum
        ]

        # Deduplicate
        seen = []
        deduped = []
        for a in attempts:
            key = (a[0], a[1], tuple(sorted(a[2].items())))
            if key not in seen:
                seen.append(key)
                deduped.append(a)

        last_exc = None
        for n_ctx, n_gpu, kwargs in deduped:
            if (n_ctx, n_gpu, kwargs) != (requested_ctx, n_gpu_layers, extra_with_flash):
                self.logger.warning(
                    f"Retrying: n_ctx={n_ctx}, n_gpu_layers={n_gpu}, "
                    f"extra={list(kwargs)}"
                )
            try:
                self._model = Llama(
                    model_path=model_path,
                    n_ctx=n_ctx,
                    n_gpu_layers=n_gpu,
                    seed=seed,
                    verbose=False,
                    **kwargs,
                )
                if n_ctx < requested_ctx:
                    self.logger.warning(
                        f"Model loaded with n_ctx={n_ctx} "
                        f"(requested {requested_ctx} reduced to fit in VRAM)"
                    )
                return  # success
            except Exception as e:
                last_exc = e
                self.logger.warning(f"Load attempt failed: {e}")

        raise RuntimeError(
            f"Failed to load {model_path} after all fallback attempts. "
            f"Last error: {last_exc}"
        )

    def generate(self, prompt: str, cfg: dict) -> str:
        self._load(cfg)
        # Off by default: the validated runs reused the cached start of the previous prompt, so a
        # different call order can tip a borderline rating. On: every prompt is computed from scratch.
        if cfg.get("reset_cache_per_call", False):
            self._model.reset()
        max_tokens = max(
            cfg.get("max_tokens", 6144),
            cfg.get("min_max_tokens", 0),
        )
        # Core sampling params. top_k / min_p are only forwarded when set in
        # config, so the default (greedy / non-reasoning) configuration is
        # unchanged; the reasoning cells set them to their developer-recommended
        # values (Qwen3 reasoning: top_k=20, min_p=0; Magistral: no top_k).
        sampling = dict(
            temperature=cfg.get("temperature", 0.0),
            top_p=cfg.get("top_p", 1.0),
            repeat_penalty=cfg.get("repeat_penalty", 1.05),
        )
        if "top_k" in cfg:
            sampling["top_k"] = cfg["top_k"]
        if "min_p" in cfg:
            sampling["min_p"] = cfg["min_p"]
        # NB: the RNG seed is set on the Llama() constructor in _load(); it is
        # not passed per call, for compatibility with older llama-cpp-python.
        if cfg.get("use_chat_completion", False):
            response = self._model.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                **sampling,
            )
            self.last_usage = dict(response.get("usage") or {})
            return response["choices"][0]["message"].get("content") or ""
        response = self._model(
            prompt,
            max_tokens=max_tokens,
            stop=None,
            **sampling,
        )
        self.last_usage = dict(response.get("usage") or {})
        return response["choices"][0]["text"]

    def count_tokens(self, text: str) -> int | None:
        """Use the loaded llama.cpp tokenizer to count tokens in ``text``."""
        if self._model is None or not text:
            return 0 if text == "" else None
        try:
            return len(self._model.tokenize(text.encode("utf-8"), add_bos=False))
        except Exception:
            return None

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None

    def cleanup(self) -> None:
        self.unload()


class VLLMBackend(LLMBackend):
    def __init__(self, cfg: dict, logger_instance: logging.Logger | None = None):
        super().__init__()
        self.logger = logger_instance or logging.getLogger(__name__)
        self._model = None
        self._cfg = cfg

    def _load(self, cfg: dict) -> None:
        if self._model is not None:
            return
        try:
            from vllm import LLM
        except ImportError:
            self.logger.error("vLLM not installed. Install with: pip install vllm")
            raise
        model_name = cfg.get("model_name", cfg.get("model_path"))
        self.logger.info(f"Loading vLLM model: {model_name}")
        # Mirror the env-var seed override from LlamaCppBackend so the same
        # determinism-run harness works for either backend.
        seed_override = os.environ.get("HAMOJO_LLM_SEED_OVERRIDE")
        if seed_override is not None:
            try:
                seed = int(seed_override)
                self.logger.info(
                    f"vLLM seed overridden by HAMOJO_LLM_SEED_OVERRIDE: "
                    f"{seed} (cfg seed was {cfg.get('seed', 42)})"
                )
            except ValueError:
                seed = cfg.get("seed", 42)
        else:
            seed = cfg.get("seed", 42)
        self._model = LLM(
            model=model_name,
            max_model_len=cfg.get("context_length", 8192),
            seed=seed,
        )

    def generate(self, prompt: str, cfg: dict) -> str:
        self._load(cfg)
        from vllm import SamplingParams
        params = SamplingParams(
            temperature=cfg.get("temperature", 0.0),
            top_p=cfg.get("top_p", 1.0),
            max_tokens=cfg.get("max_tokens", 6144),
        )
        outputs = self._model.generate([prompt], params)
        return outputs[0].outputs[0].text

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None

    def cleanup(self) -> None:
        self.unload()


_BACKENDS: dict[str, type[LLMBackend]] = {
    "llama_cpp": LlamaCppBackend,
    "vllm": VLLMBackend,
}


def get_llm_backend(
    backend_name: str,
    cfg: dict,
    logger_instance: logging.Logger | None = None,
) -> LLMBackend:
    cls = _BACKENDS.get(backend_name)
    if cls is None:
        raise ValueError(
            f"Unknown LLM backend: {backend_name!r}. "
            f"Available: {list(_BACKENDS)}"
        )
    return cls(cfg, logger_instance=logger_instance)