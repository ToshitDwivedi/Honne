"""Central configuration for the OneInbox emotion-confidence handoff pipeline.

Everything the pipeline needs to know about *where things live* and *how the
gate behaves* is collected here in one dataclass so the notebook can construct a
single ``Config`` object and thread it through every stage. This keeps the rest
of the code free of hard-coded paths and magic numbers, which is what makes the
same package runnable unchanged on a Kaggle GPU box, a laptop, or CI.

The defaults are chosen for Kaggle:
- models are pulled from the Hugging Face hub (enable "Internet" on the notebook)
  OR pointed at a directory you uploaded as a Kaggle dataset via ``model_cache``;
- dataset roots default to the conventional ``/kaggle/input/...`` layout but are
  fully overridable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Tuple


def _default_device() -> str:
    """Return ``"cuda"`` when a GPU is visible, else ``"cpu"``.

    Imported lazily so that merely importing :mod:`config` never forces torch to
    load (useful in the ASR/prosody-only paths and in tests).
    """
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


@dataclass
class Config:
    # ---- Filesystem -----------------------------------------------------
    # Root under which uploaded Kaggle datasets live. On Kaggle this is
    # ``/kaggle/input``; locally it can be any folder.
    dataset_root: Path = Path("/kaggle/input")
    # Optional explicit roots for the two validation corpora. If left None the
    # loaders will try to auto-discover them beneath ``dataset_root``.
    jvnv_root: Optional[Path] = None
    wrime_path: Optional[Path] = None
    # Where to cache / find model weights. If you uploaded models as a Kaggle
    # dataset (offline mode), set this to that directory.
    model_cache: Optional[Path] = None
    # Where trained artifacts (fusion classifier, scalers, reports) are written.
    artifacts_dir: Path = Path("/kaggle/working/artifacts")

    # ---- ASR ------------------------------------------------------------
    # "faster-whisper" (kotoba-whisper compatible, robust, GPU) or
    # "reazonspeech" (JP-specialised, sherpa-onnx, CPU-friendly).
    asr_backend: str = "faster-whisper"
    asr_model: str = "large-v3"
    asr_compute_type: str = "float16"
    language: str = "ja"

    # ---- Text features --------------------------------------------------
    # Multilingual sentence embedding model. e5 handles Japanese well and is
    # small enough to run alongside the LLM on a single T4.
    text_embedding_model: str = "intfloat/multilingual-e5-base"

    # ---- Decision / generation LLM -------------------------------------
    # Qwen3 is Apache-2.0 and strong on Japanese pragmatics. Override with any
    # HF chat model id, or a local path from an uploaded dataset.
    llm_model: str = "Qwen/Qwen3-8B"
    # Fallbacks tried in order if ``llm_model`` cannot be loaded (e.g. the exact
    # id is unavailable in your environment).
    llm_fallbacks: Tuple[str, ...] = (
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-3B-Instruct",
    )
    llm_max_new_tokens: int = 256
    llm_temperature: float = 0.3
    llm_load_in_4bit: bool = True  # fits a 7-8B model comfortably on one T4

    # ---- Confidence gate ------------------------------------------------
    # If the fusion classifier's confidence >= proceed_threshold -> proceed.
    # Between the two thresholds -> ask ONE clarifying question.
    # Below escalate_threshold AND negative-leaning -> escalate to a human.
    proceed_threshold: float = 0.65
    escalate_threshold: float = 0.45
    # Emotions that make a low-confidence read a churn/CSAT risk rather than a
    # benign ambiguity. Names MUST match the canonical label space in
    # ``data.CANONICAL_EMOTIONS`` ("sad", not "sadness").
    negative_emotions: Tuple[str, ...] = ("anger", "sad", "disgust", "fear")
    # Minimum summed probability mass on negative emotions to treat a
    # low-confidence utterance as an escalation candidate.
    negative_mass_threshold: float = 0.35

    # ---- Misc -----------------------------------------------------------
    device: str = field(default_factory=_default_device)
    seed: int = 42

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        # Coerce string paths (handy when building from notebook widgets / argv).
        for attr in ("dataset_root", "jvnv_root", "wrime_path", "model_cache", "artifacts_dir"):
            val = getattr(self, attr)
            if val is not None and not isinstance(val, Path):
                setattr(self, attr, Path(val))
        if self.model_cache is not None:
            # Point HF + sentence-transformers at the offline cache.
            os.environ.setdefault("HF_HOME", str(self.model_cache))
            os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(self.model_cache))
        Path(self.artifacts_dir).mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        d = asdict(self)
        # Make it JSON-friendly for logging into the Analytics store.
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}
