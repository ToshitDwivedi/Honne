"""Speech-to-text with word-level timestamps.

The transcript alone is the *lossy* channel this whole project is about, but we
still need it: it feeds the LLM and the text-embedding side of the fusion layer,
and its **word timestamps** feed the prosody stage's speaking-rate calculation.

Two interchangeable backends:

- ``faster-whisper`` (default): CTranslate2 build of Whisper / kotoba-whisper.
  Robust, GPU-accelerated, gives word timestamps and per-word probabilities. A
  natural home for ``kotoba-whisper-v2.0`` (distilled, ~6x faster) in bilingual
  JA/EN deployments.
- ``reazonspeech`` (sherpa-onnx): Japanese-specialised, CPU-friendly, ships
  quantised. Selected via ``Config.asr_backend = "reazonspeech"``.

Both return the same :class:`ASRResult`, so nothing downstream cares which ran.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .config import Config
from .logging_utils import get_logger

logger = get_logger("asr")


@dataclass
class Word:
    text: str
    start: float
    end: float
    prob: float = 1.0  # ASR confidence in [0, 1]; a *transcription* confidence


@dataclass
class ASRResult:
    text: str
    words: List[Word] = field(default_factory=list)
    language: str = "ja"
    #: Mean per-word ASR confidence — note this is orthogonal to the *emotional*
    #: confidence the gate reasons about. Kept so we can distinguish "the model
    #: mis-heard" from "the model heard fine but the meaning is ambiguous."
    asr_confidence: float = 1.0

    @property
    def n_words(self) -> int:
        return len(self.words) if self.words else len(self.text.split())


class Transcriber:
    """Lazily-initialised ASR wrapper. Construct once, reuse across a batch."""

    def __init__(self, config: Config):
        self.config = config
        self._backend = None
        self._backend_name = config.asr_backend

    # -- backend loading ------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._backend is not None:
            return
        if self._backend_name == "faster-whisper":
            self._load_faster_whisper()
        elif self._backend_name == "reazonspeech":
            self._load_reazonspeech()
        else:
            raise ValueError(f"unknown asr_backend: {self._backend_name!r}")

    def _load_faster_whisper(self) -> None:
        from faster_whisper import WhisperModel

        device = "cuda" if self.config.device == "cuda" else "cpu"
        compute_type = self.config.asr_compute_type if device == "cuda" else "int8"
        logger.info(
            "loading faster-whisper '%s' on %s (%s)",
            self.config.asr_model, device, compute_type,
        )
        self._backend = WhisperModel(
            self.config.asr_model,
            device=device,
            compute_type=compute_type,
            download_root=str(self.config.model_cache) if self.config.model_cache else None,
        )

    def _load_reazonspeech(self) -> None:
        # sherpa-onnx exposes ReazonSpeech-k2 as an offline recognizer. We keep
        # the import local so the dependency is only needed when this backend is
        # actually selected.
        import sherpa_onnx  # noqa: F401  (import validates availability)

        logger.info("reazonspeech backend selected; expects a sherpa-onnx model dir")
        if not self.config.model_cache:
            raise ValueError(
                "reazonspeech backend needs Config.model_cache pointing at the "
                "unpacked sherpa-onnx ReazonSpeech model directory"
            )
        self._backend = _ReazonWrapper(Path(self.config.model_cache))

    # -- inference ------------------------------------------------------
    def transcribe(self, audio_path: str | Path) -> ASRResult:
        self._ensure_loaded()
        if self._backend_name == "faster-whisper":
            return self._transcribe_fw(audio_path)
        return self._backend.transcribe(str(audio_path), self.config.language)

    def _transcribe_fw(self, audio_path: str | Path) -> ASRResult:
        segments, info = self._backend.transcribe(
            str(audio_path),
            language=self.config.language,
            word_timestamps=True,
            vad_filter=True,  # trims leading/trailing noise; prosody uses raw audio anyway
        )
        words: List[Word] = []
        texts: List[str] = []
        probs: List[float] = []
        for seg in segments:
            texts.append(seg.text)
            for w in (seg.words or []):
                words.append(Word(text=w.word, start=w.start, end=w.end, prob=w.probability))
                probs.append(w.probability)
        text = "".join(texts).strip()
        return ASRResult(
            text=text,
            words=words,
            language=info.language or self.config.language,
            asr_confidence=float(sum(probs) / len(probs)) if probs else 1.0,
        )


class _ReazonWrapper:
    """Thin adapter around a sherpa-onnx offline recognizer.

    Kept deliberately small: sherpa-onnx's exact class names shift between
    releases, so we resolve the recognizer via its documented factory and fall
    back with a clear error rather than guessing.
    """

    def __init__(self, model_dir: Path):
        import sherpa_onnx

        # ReazonSpeech-k2 ships transducer files; names follow sherpa-onnx docs.
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(model_dir / "encoder.onnx"),
            decoder=str(model_dir / "decoder.onnx"),
            joiner=str(model_dir / "joiner.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=2,
            decoding_method="greedy_search",
        )

    def transcribe(self, audio_path: str, language: str) -> ASRResult:
        import soundfile as sf

        samples, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        stream = self.recognizer.create_stream()
        stream.accept_waveform(sr, samples)
        self.recognizer.decode_stream(stream)
        res = stream.result
        words: List[Word] = []
        # sherpa returns per-token timestamps when available.
        toks = getattr(res, "tokens", None) or []
        stamps = getattr(res, "timestamps", None) or []
        for tok, ts in zip(toks, stamps):
            words.append(Word(text=tok, start=float(ts), end=float(ts)))
        return ASRResult(text=res.text, words=words, language=language)
