"""Prosody extraction — the signal STT throws away.

This is the module that makes the whole project voice-specific rather than "an
LLM with a clever prompt." Given a waveform (and, optionally, ASR word
timestamps) it reconstructs the *how it was said* channel:

- **Pitch (F0)**: mean / range / slope. A flat, compressed contour on an
  otherwise polite phrase is the classic marker of suppressed frustration.
- **Pause structure**: leading silence before the answer, longest internal
  pause, pause-to-speech ratio. The "900ms pause before 大丈夫です" case lives
  here.
- **Energy / intensity**: loudness mean and dynamics.
- **Speaking rate & articulation rate**: fast/clipped vs. slow/hesitant.
- **Voice quality (jitter / shimmer / HNR)**: micro-instability that tracks
  emotional arousal and is invisible to text.

We use Praat (via :mod:`parselmouth`) for the pitch/voice-quality measures it is
the reference implementation for, and :mod:`librosa` for silence segmentation
and energy. Every feature degrades gracefully to ``0.0`` / ``NaN`` rather than
raising, because in production one bad clip must never take down the batch.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

from .logging_utils import get_logger

logger = get_logger("prosody")

AudioLike = Union[str, Path, np.ndarray]

# Canonical target sample rate. Praat pitch analysis is happy at 16 kHz and it
# matches typical ASR front-ends, so we resample everything to this.
TARGET_SR = 16_000


@dataclass
class ProsodyFeatures:
    """A fixed-width, model-ready view of one utterance's prosody.

    Field order is the vector order used by the fusion classifier; keep them in
    sync via :meth:`to_vector` / :attr:`FEATURE_NAMES`.
    """

    duration_s: float = 0.0

    # Pitch (Hz and semitone-normalised dynamics)
    f0_mean: float = 0.0
    f0_std: float = 0.0
    f0_min: float = 0.0
    f0_max: float = 0.0
    f0_range_st: float = 0.0          # range in semitones (perceptual)
    f0_slope: float = 0.0             # linear trend across the utterance (Hz/s)
    voiced_fraction: float = 0.0      # share of frames that are voiced

    # Energy / intensity
    intensity_mean_db: float = 0.0
    intensity_std_db: float = 0.0
    intensity_range_db: float = 0.0

    # Pause / timing structure
    leading_silence_s: float = 0.0    # latency before the person starts talking
    trailing_silence_s: float = 0.0
    n_pauses: float = 0.0             # internal pauses (> pause_min_s)
    total_pause_s: float = 0.0
    longest_pause_s: float = 0.0
    pause_ratio: float = 0.0          # silence / total duration
    speech_rate_wps: float = 0.0      # words per second over whole clip
    articulation_rate_wps: float = 0.0  # words per second over *speech* only

    # Voice quality (arousal / stress correlates)
    jitter_local: float = 0.0
    shimmer_local: float = 0.0
    hnr_db: float = 0.0               # harmonics-to-noise ratio

    @classmethod
    def feature_names(cls) -> List[str]:
        """Ordered names of the numeric features (== :meth:`to_vector` order)."""
        return [f.name for f in fields(cls) if not f.name.startswith("_")]

    def to_vector(self) -> np.ndarray:
        vec = np.array([getattr(self, name) for name in self.feature_names()], dtype=np.float32)
        # Replace any NaN/inf that slipped through so downstream sklearn is safe.
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if not k.startswith("_")}

    def summary(self) -> str:
        """A short human-readable string handed to the LLM prompt.

        The LLM never sees raw floats; it sees a compact prosodic description so
        it can reason about *how* something was said, e.g.
        ``"flat pitch (range 1.8 st), 0.9s pause before answering, quiet"``.
        """
        parts: List[str] = []
        if self.f0_range_st < 3.0:
            parts.append(f"平坦で抑揚の乏しい声（ピッチ変化 {self.f0_range_st:.1f} 半音）")
        elif self.f0_range_st > 8.0:
            parts.append(f"抑揚の大きい声（ピッチ変化 {self.f0_range_st:.1f} 半音）")
        if self.leading_silence_s >= 0.6:
            parts.append(f"返答まで {self.leading_silence_s:.1f} 秒の間")
        if self.longest_pause_s >= 0.5:
            parts.append(f"ためらい（最長 {self.longest_pause_s:.1f} 秒の沈黙）")
        if self.intensity_mean_db and self.intensity_mean_db < 55:
            parts.append("小さめの声・低い声量")
        if self.speech_rate_wps and self.speech_rate_wps > 6:
            parts.append("早口・ぶっきらぼうな話し方")
        elif self.speech_rate_wps and self.speech_rate_wps < 2.5:
            parts.append("ゆっくりとした話し方")
        if self.jitter_local > 0.02 or self.shimmer_local > 0.08:
            parts.append("声質が不安定")
        return "、".join(parts) if parts else "特筆すべき音声的特徴なし（中立的）"

    def summary_en(self) -> str:
        """English-language variant of :meth:`summary` (for logs/debugging)."""
        parts: List[str] = []
        if self.f0_range_st < 3.0:
            parts.append(f"flat/compressed pitch (range {self.f0_range_st:.1f} st)")
        elif self.f0_range_st > 8.0:
            parts.append(f"wide pitch movement (range {self.f0_range_st:.1f} st)")
        if self.leading_silence_s >= 0.6:
            parts.append(f"{self.leading_silence_s:.1f}s pause before answering")
        if self.longest_pause_s >= 0.5:
            parts.append(f"hesitation (longest internal pause {self.longest_pause_s:.1f}s)")
        if self.intensity_mean_db and self.intensity_mean_db < 55:
            parts.append("quiet / low energy")
        if self.speech_rate_wps and self.speech_rate_wps > 6:
            parts.append("fast/clipped delivery")
        elif self.speech_rate_wps and self.speech_rate_wps < 2.5:
            parts.append("slow delivery")
        if self.jitter_local > 0.02 or self.shimmer_local > 0.08:
            parts.append("unsteady voice quality")
        return "; ".join(parts) if parts else "neutral prosody, no strong markers"


# ---------------------------------------------------------------------------
# Loading / preprocessing
# ---------------------------------------------------------------------------

def load_audio(audio: AudioLike, sr: Optional[int] = None) -> tuple[np.ndarray, int]:
    """Load ``audio`` to a mono float32 waveform at :data:`TARGET_SR`.

    Accepts a path or an already-loaded array (in which case ``sr`` is required).
    """
    import librosa

    if isinstance(audio, (str, Path)):
        y, sr_out = librosa.load(str(audio), sr=TARGET_SR, mono=True)
        return y.astype(np.float32), sr_out
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim > 1:  # (channels, n) or (n, channels) -> mono
        y = y.mean(axis=0 if y.shape[0] < y.shape[1] else 1)
    if sr is None:
        raise ValueError("sr must be provided when passing a raw array")
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
    return y, TARGET_SR


# ---------------------------------------------------------------------------
# Individual feature groups (each isolated so one failure never kills the rest)
# ---------------------------------------------------------------------------

def _pitch_features(sound, feats: ProsodyFeatures) -> None:
    try:
        import parselmouth

        pitch = sound.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=500.0)
        f0 = pitch.selected_array["frequency"]
        voiced = f0[f0 > 0]
        feats.voiced_fraction = float(len(voiced) / max(len(f0), 1))
        if voiced.size >= 2:
            feats.f0_mean = float(np.mean(voiced))
            feats.f0_std = float(np.std(voiced))
            feats.f0_min = float(np.min(voiced))
            feats.f0_max = float(np.max(voiced))
            # Perceptual range in semitones relative to the min.
            feats.f0_range_st = float(12.0 * np.log2(feats.f0_max / max(feats.f0_min, 1e-6)))
            # Linear slope of voiced F0 across real time.
            times = np.arange(len(f0))[f0 > 0] * 0.01
            if times.size >= 2 and np.ptp(times) > 0:
                feats.f0_slope = float(np.polyfit(times, voiced, 1)[0])
    except Exception as exc:  # pragma: no cover - depends on optional binary
        logger.debug("pitch extraction failed: %s", exc)


def _intensity_features(sound, feats: ProsodyFeatures) -> None:
    try:
        intensity = sound.to_intensity(time_step=0.01)
        vals = intensity.values[0]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            feats.intensity_mean_db = float(np.mean(vals))
            feats.intensity_std_db = float(np.std(vals))
            feats.intensity_range_db = float(np.ptp(vals))
    except Exception as exc:  # pragma: no cover
        logger.debug("intensity extraction failed: %s", exc)


def _voice_quality_features(sound, feats: ProsodyFeatures) -> None:
    """Jitter / shimmer / HNR via Praat's point-process machinery."""
    try:
        from parselmouth.praat import call

        point_process = call(sound, "To PointProcess (periodic, cc)", 60.0, 500.0)
        feats.jitter_local = float(
            call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        )
        feats.shimmer_local = float(
            call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        )
        harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 60.0, 0.1, 1.0)
        feats.hnr_db = float(call(harmonicity, "Get mean", 0, 0))
    except Exception as exc:  # pragma: no cover
        logger.debug("voice-quality extraction failed: %s", exc)


def _timing_features(
    y: np.ndarray,
    sr: int,
    feats: ProsodyFeatures,
    n_words: Optional[int],
    pause_min_s: float,
    top_db: float,
) -> None:
    """Silence/pause structure and speaking rate from energy segmentation."""
    import librosa

    feats.duration_s = float(len(y) / sr)
    if feats.duration_s <= 0:
        return

    # Non-silent intervals as [start, end] sample indices.
    intervals = librosa.effects.split(y, top_db=top_db)
    if intervals.size == 0:
        # Whole clip is silence.
        feats.leading_silence_s = feats.duration_s
        feats.pause_ratio = 1.0
        return

    starts = intervals[:, 0] / sr
    ends = intervals[:, 1] / sr
    feats.leading_silence_s = float(starts[0])
    feats.trailing_silence_s = float(feats.duration_s - ends[-1])

    # Internal gaps between voiced segments == pauses.
    gaps = starts[1:] - ends[:-1]
    real_pauses = gaps[gaps >= pause_min_s]
    feats.n_pauses = float(real_pauses.size)
    feats.total_pause_s = float(real_pauses.sum())
    feats.longest_pause_s = float(real_pauses.max()) if real_pauses.size else 0.0

    speech_s = float((ends - starts).sum())
    total_silence = feats.duration_s - speech_s
    feats.pause_ratio = float(total_silence / feats.duration_s)

    if n_words:
        feats.speech_rate_wps = float(n_words / feats.duration_s)
        feats.articulation_rate_wps = float(n_words / speech_s) if speech_s > 0 else 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_prosody(
    audio: AudioLike,
    sr: Optional[int] = None,
    n_words: Optional[int] = None,
    word_timestamps: Optional[Sequence[dict]] = None,
    pause_min_s: float = 0.25,
    top_db: float = 30.0,
) -> ProsodyFeatures:
    """Extract a :class:`ProsodyFeatures` from one utterance.

    Parameters
    ----------
    audio:
        Path to an audio file, or a raw waveform (then pass ``sr``).
    n_words / word_timestamps:
        Word count (or per-word timing dicts from the ASR stage) used to compute
        speaking/articulation rate. If both are given, ``word_timestamps`` wins.
    pause_min_s:
        Minimum gap counted as a "pause" rather than a normal inter-word gap.
    top_db:
        Threshold below reference peak treated as silence for segmentation.
    """
    feats = ProsodyFeatures()
    try:
        y, sr = load_audio(audio, sr)
    except Exception as exc:
        logger.warning("could not load audio %r: %s", audio, exc)
        return feats

    if word_timestamps is not None:
        n_words = len(word_timestamps)

    # librosa-based timing/energy always runs (no native binary needed).
    _timing_features(y, sr, feats, n_words, pause_min_s, top_db)

    # Praat-based measures (optional dependency); isolated so absence is benign.
    try:
        import parselmouth

        sound = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
        _pitch_features(sound, feats)
        _intensity_features(sound, feats)
        _voice_quality_features(sound, feats)
    except Exception as exc:  # pragma: no cover
        logger.debug("parselmouth unavailable, skipping pitch/voice-quality: %s", exc)

    return feats


def extract_prosody_batch(audios: Sequence[AudioLike], **kwargs) -> List[ProsodyFeatures]:
    """Vectorise :func:`extract_prosody` over many clips with progress logging."""
    out: List[ProsodyFeatures] = []
    total = len(audios)
    for i, a in enumerate(audios, 1):
        out.append(extract_prosody(a, **kwargs))
        if i % 50 == 0 or i == total:
            logger.info("prosody: %d/%d clips", i, total)
    return out


def features_to_matrix(feats: Sequence[ProsodyFeatures]) -> np.ndarray:
    """Stack a list of :class:`ProsodyFeatures` into an ``(n, d)`` matrix."""
    if not feats:
        return np.zeros((0, len(ProsodyFeatures.feature_names())), dtype=np.float32)
    return np.vstack([f.to_vector() for f in feats])
