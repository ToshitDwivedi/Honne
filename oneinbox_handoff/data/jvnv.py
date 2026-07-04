"""JVNV loader — Japanese emotional speech (audio + text, 6 emotions).

JVNV ships as per-speaker folders of ``.wav`` files whose emotion is encoded in
the path / filename, plus transcripts. Exact directory layouts differ slightly
between mirrors and releases, so this loader is written to be *robust to layout*:
it globs every wav under the root, infers the emotion from the path using the
canonical label map, and pairs a transcript when a matching text file or a
manifest (``.csv``/``.tsv``) is present.

If your uploaded copy has a manifest with explicit columns, point
:func:`load_jvnv` at it via ``manifest=...`` and it is used directly.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Optional

from ..logging_utils import get_logger
from . import Sample, normalise_emotion

logger = get_logger("data.jvnv")

_EMOTION_TOKENS = ["anger", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def _emotion_from_path(p: Path) -> Optional[str]:
    """Infer canonical emotion from any path component or filename token."""
    parts = [seg.lower() for seg in p.parts]
    stem_tokens = p.stem.lower().replace("-", "_").split("_")
    for token in (*parts, *stem_tokens):
        canon = normalise_emotion(token)
        if canon:
            return canon
    return None


def _find_transcript(wav: Path) -> str:
    """Look for a sibling transcript (``.txt``/``.lab``) next to the wav."""
    for ext in (".txt", ".lab", ".transcript"):
        cand = wav.with_suffix(ext)
        if cand.exists():
            try:
                return cand.read_text(encoding="utf-8").strip()
            except Exception:
                return cand.read_text(errors="ignore").strip()
    return ""


def _load_from_manifest(manifest: Path, root: Path) -> List[Sample]:
    samples: List[Sample] = []
    delim = "\t" if manifest.suffix.lower() in {".tsv", ".txt"} else ","
    with manifest.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        # tolerate a variety of column names
        cols = {c.lower(): c for c in (reader.fieldnames or [])}
        path_col = next((cols[c] for c in ("path", "wav", "audio", "file", "filename") if c in cols), None)
        emo_col = next((cols[c] for c in ("emotion", "label", "emo") if c in cols), None)
        text_col = next((cols[c] for c in ("text", "transcript", "sentence", "utterance") if c in cols), None)
        spk_col = next((cols[c] for c in ("speaker", "spk", "actor") if c in cols), None)
        lvl_col = next((cols[c] for c in ("level", "intensity") if c in cols), None)
        if not path_col or not emo_col:
            logger.warning("manifest missing path/emotion columns; falling back to glob")
            return []
        for row in reader:
            rel = row[path_col].strip()
            wav = (root / rel) if not Path(rel).is_absolute() else Path(rel)
            emo = normalise_emotion(row[emo_col])
            if emo is None:
                continue
            samples.append(
                Sample(
                    audio_path=wav,
                    text=(row.get(text_col, "") if text_col else "").strip(),
                    emotion=emo,
                    speaker=(row.get(spk_col) if spk_col else None),
                    level=(row.get(lvl_col) if lvl_col else None),
                    source="jvnv",
                )
            )
    return samples


def load_jvnv(
    root: str | Path,
    manifest: Optional[str | Path] = None,
    max_samples: Optional[int] = None,
) -> List[Sample]:
    """Load JVNV samples from ``root``.

    Parameters
    ----------
    root:
        Directory containing the JVNV wavs (recursively).
    manifest:
        Optional explicit CSV/TSV manifest; used directly when given/valid.
    max_samples:
        Cap for quick notebook runs.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"JVNV root not found: {root}")

    samples: List[Sample] = []
    if manifest is not None and Path(manifest).exists():
        samples = _load_from_manifest(Path(manifest), root)

    if not samples:
        # auto-discover a manifest if one exists at the root
        for cand in (*root.glob("*.csv"), *root.glob("*.tsv")):
            samples = _load_from_manifest(cand, root)
            if samples:
                logger.info("used auto-discovered manifest: %s", cand.name)
                break

    if not samples:
        wavs = sorted(root.rglob("*.wav"))
        logger.info("globbed %d wav files under %s", len(wavs), root)
        for wav in wavs:
            emo = _emotion_from_path(wav)
            if emo is None:
                continue
            samples.append(
                Sample(
                    audio_path=wav,
                    text=_find_transcript(wav),
                    emotion=emo,
                    speaker=wav.parent.name,
                    source="jvnv",
                )
            )

    if max_samples:
        samples = samples[:max_samples]
    logger.info("loaded %d JVNV samples across emotions %s",
                len(samples), sorted({s.emotion for s in samples}))
    return samples
