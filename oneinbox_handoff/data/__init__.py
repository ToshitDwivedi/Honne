"""Dataset loaders for validation corpora + the hand-built demo set.

Everything returns lists of :class:`Sample` (audio-bearing) or, for WRIME,
a DataFrame, so the notebook can treat sources uniformly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class Sample:
    """One labelled utterance used for training/benchmarking the fusion layer."""

    audio_path: Optional[Path]      # None for text-only rows (e.g. WRIME)
    text: str
    emotion: str                    # normalised emotion label (see EMOTION_MAP)
    speaker: Optional[str] = None
    source: str = ""                # "jvnv" | "ogvc" | "demo" | ...
    level: Optional[str] = None     # intensity level when the corpus provides it
    meta: Dict[str, object] = field(default_factory=dict)


# Canonical emotion label space the fusion classifier trains on. Individual
# corpora map their own labels onto these so a single model spans sources.
CANONICAL_EMOTIONS = ["anger", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# Aliases seen across JVNV / JTES / OGVC / WRIME into the canonical set.
EMOTION_MAP = {
    # english
    "anger": "anger", "angry": "anger",
    "disgust": "disgust",
    "fear": "fear", "fearful": "fear", "anxiety": "fear",
    "happy": "happy", "happiness": "happy", "joy": "happy",
    "sad": "sad", "sadness": "sad",
    "surprise": "surprise", "surprised": "surprise",
    "neutral": "neutral", "calm": "neutral",
    # WRIME's two extra Plutchik emotions have no canonical acoustic class; keep
    # them as lowercase passthroughs so text-domain reporting stays consistent.
    "anticipation": "anticipation", "trust": "trust",
    # japanese (WRIME / JTES headers)
    "喜び": "happy", "悲しみ": "sad", "怒り": "anger", "恐怖": "fear",
    "驚き": "surprise", "嫌悪": "disgust", "中立": "neutral", "平静": "neutral",
    # abbreviations sometimes used in filenames
    "ang": "anger", "dis": "disgust", "fea": "fear", "hap": "happy",
    "sad_": "sad", "sur": "surprise", "neu": "neutral",
}


def normalise_emotion(raw: str) -> Optional[str]:
    """Map a corpus-specific label onto the canonical set, or None if unknown."""
    if raw is None:
        return None
    key = str(raw).strip().lower()
    if key in EMOTION_MAP:
        return EMOTION_MAP[key]
    # try prefix match against canonical names (handles 'happiness2' etc.)
    for canon in CANONICAL_EMOTIONS:
        if key.startswith(canon[:3]):
            return canon
    return EMOTION_MAP.get(raw)  # last try with original casing (japanese)


#: Which canonical emotions the gate treats as churn/CSAT risk. Mirrors the
#: default in :class:`~oneinbox_handoff.config.Config.negative_emotions`.
NEGATIVE_EMOTIONS = ["anger", "disgust", "fear", "sad"]
