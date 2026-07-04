"""WRIME loader — text-only, but with the *perception gap* this project is about.

WRIME labels each post twice: once by the writer (what they *meant*) and once by
several readers (what was *perceived*). That gap between intended and perceived
emotion is the text-domain analogue of the 大丈夫です problem, so we expose it as
a first-class quantity: for each row we compute the writer's dominant emotion,
the readers' averaged dominant emotion, and whether they disagree.

Loading strategy (in order of robustness):

1. :func:`load_wrime_github` — pull the canonical TSV straight from the source
   repo (``ids-cv/wrime``). This is the recommended path: it's plain tab-
   separated data with **no loading script**, so it works with any ``datasets``/
   ``pandas`` version and needs only outbound HTTPS.
2. :func:`load_wrime` — parse a local (or URL) TSV/CSV you already have.
3. :func:`load_wrime_hf` — the old Hugging Face ``datasets`` path. Kept only as a
   fallback; modern ``datasets`` (>=3.0) refuses script-based repos like
   ``shunk031/wrime``, so this typically fails now and defers to (1).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from ..logging_utils import get_logger
from . import CANONICAL_EMOTIONS, normalise_emotion

logger = get_logger("data.wrime")

# WRIME's eight Plutchik emotions (Japanese headers) -> canonical (subset).
_WRIME_EMOTIONS_JA = ["喜び", "悲しみ", "期待", "驚き", "怒り", "恐怖", "嫌悪", "信頼"]

# The eight English emotion keys used across WRIME columns / the HF dataset.
_WRIME_EMOTIONS_EN = [
    "joy", "sadness", "anticipation", "surprise", "anger", "fear", "disgust", "trust",
]

# Raw TSVs in the canonical source repo (no loading script).
_GITHUB_TSV = "https://raw.githubusercontent.com/ids-cv/wrime/master/wrime-{version}.tsv"


def _looks_like_url(s) -> bool:
    return isinstance(s, str) and s.startswith(("http://", "https://"))


def _enrich(df):
    """Add writer/reader dominant emotion + perception_gap to a wide WRIME frame.

    Works on the standard WRIME TSV schema: a ``Sentence`` column plus
    ``Writer_<Emotion>`` and ``Avg. Readers_<Emotion>`` intensity columns.
    """
    import pandas as pd

    text_col = next((c for c in df.columns if c.lower() in
                     ("sentence", "text", "utterance")), df.columns[0])

    # Restrict to the 8 emotion columns only — WRIME also ships a *_Sentiment
    # polarity column under the same prefix, which must NOT enter the argmax.
    emo_set = {e.lower() for e in _WRIME_EMOTIONS_EN}

    def _emo_cols(prefixes):
        cols = [c for c in df.columns if c.startswith(prefixes)]
        return [c for c in cols if c.split("_")[-1].lower() in emo_set]

    writer_cols = _emo_cols(("Writer_", "writer_"))
    reader_cols = _emo_cols(("Avg. Readers_", "Avg. Readers"))
    if not reader_cols:  # fall back to a single reader block if no average present
        reader_cols = _emo_cols(("Reader1_", "Reader_", "reader_"))

    out = pd.DataFrame({"text": df[text_col].astype(str)})
    if writer_cols and reader_cols:
        # idxmax over the intensity columns -> "Writer_Joy"; take the emotion tail.
        out["writer_emotion_raw"] = df[writer_cols].idxmax(axis=1).str.split("_").str[-1]
        out["reader_emotion_raw"] = df[reader_cols].idxmax(axis=1).str.split("_").str[-1]
        out["writer_emotion"] = out["writer_emotion_raw"].map(lambda x: normalise_emotion(x) or x)
        out["reader_emotion"] = out["reader_emotion_raw"].map(lambda x: normalise_emotion(x) or x)
        out["perception_gap"] = out["writer_emotion_raw"] != out["reader_emotion_raw"]
        logger.info(
            "WRIME: %d rows, perception gap (writer!=reader dominant) in %.1f%%",
            len(out), 100 * float(out["perception_gap"].mean()),
        )
    else:
        logger.warning("WRIME: could not locate Writer_*/Avg. Readers_* columns")
    return out


def load_wrime_github(version: str = "ver2", max_rows: Optional[int] = None):
    """Load WRIME from the source GitHub TSV (recommended). ``version`` in
    ``{"ver1", "ver2"}``."""
    import pandas as pd

    url = _GITHUB_TSV.format(version=version)
    logger.info("downloading WRIME %s TSV from %s", version, url)
    df = pd.read_csv(url, sep="\t")
    if max_rows:
        df = df.head(max_rows)
    return _enrich(df)


def load_wrime(path: str | Path, max_rows: Optional[int] = None):
    """Load WRIME from a local (or URL) TSV/CSV, enriched with perception-gap
    columns. Accepts the canonical WRIME wide schema."""
    import pandas as pd

    is_url = _looks_like_url(path)
    if not is_url and not Path(path).exists():
        raise FileNotFoundError(f"WRIME file not found: {path}")

    suffix = (path if is_url else str(path)).lower()
    sep = "\t" if suffix.endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(path, sep=sep)
    if max_rows:
        df = df.head(max_rows)
    return _enrich(df)


def load_wrime_hf(
    name: str = "ver2",
    max_rows: Optional[int] = None,
    splits=("train", "validation", "test"),
    trust_remote_code: bool = True,
):
    """Legacy Hugging Face ``datasets`` path — falls back to GitHub on failure.

    Modern ``datasets`` (>=3.0) no longer runs dataset loading scripts, so
    ``shunk031/wrime`` (script-based) raises here; we catch that and defer to
    :func:`load_wrime_github`, which needs no ``datasets`` library at all.
    """
    try:
        import pandas as pd
        from datasets import load_dataset, get_dataset_config_names

        try:
            available = get_dataset_config_names("shunk031/wrime")
            if name not in available:
                name = next((c for c in available if name in c), available[0])
        except Exception:
            pass
        ds = load_dataset("shunk031/wrime", name=name)

        def _dominant(d: dict) -> str:
            vals = {k: d.get(k, 0) for k in _WRIME_EMOTIONS_EN if k in d}
            if not vals:
                vals = {k: v for k, v in d.items() if isinstance(v, (int, float))}
            return max(vals, key=lambda k: vals[k])

        rows = []
        for split in splits:
            if split not in ds:
                continue
            for ex in ds[split]:
                writer = ex.get("writer") or {}
                readers = ex.get("avg_readers") or ex.get("reader1") or {}
                if not writer or not readers:
                    continue
                w, r = _dominant(writer), _dominant(readers)
                rows.append({
                    "text": ex.get("sentence", ""),
                    "writer_emotion_raw": w, "reader_emotion_raw": r,
                    "writer_emotion": normalise_emotion(w) or w,
                    "reader_emotion": normalise_emotion(r) or r,
                    "perception_gap": w != r, "split": split,
                })
                if max_rows and len(rows) >= max_rows:
                    break
            if max_rows and len(rows) >= max_rows:
                break
        df = pd.DataFrame(rows)
        if len(df):
            logger.info("WRIME (HF %s): %d rows, gap %.1f%%",
                        name, len(df), 100 * float(df["perception_gap"].mean()))
        return df
    except Exception as exc:
        logger.warning("HF datasets path failed (%s); falling back to GitHub TSV", exc)
        return load_wrime_github(version=name if name.startswith("ver") else "ver2",
                                 max_rows=max_rows)
