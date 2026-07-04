"""Text-side features for the fusion layer.

The transcript still carries *most* of the signal in the easy cases; prosody is
what disambiguates the hard ones. So the fusion classifier gets both:

1. A dense **sentence embedding** (multilingual E5) capturing lexical/semantic
   content of the utterance (and, optionally, recent dialogue history).
2. A handful of **interpretable lexical flags** for the specific Japanese
   constructions this project is about — the phrases whose face-value reading is
   a known trap (大丈夫です, 結構です, 考えておきます, ...). These give the model
   an explicit hook on the ambiguous-phrase cases and make the demo legible.

Keeping the lexical flags separate from the black-box embedding is deliberate:
in the recruiter conversation you can point at exactly which cue fired.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .logging_utils import get_logger

logger = get_logger("text")


# Phrases whose literal transcript reading systematically misleads a naive LLM.
# Grouped by the failure mode they create. These are *cues*, not verdicts — the
# whole point is that prosody decides which reading is right.
AMBIGUOUS_PHRASES = {
    # closing / de-escalation phrases that can hide frustration (Support)
    "reassurance_or_frustration": [
        "大丈夫", "だいじょうぶ", "問題ない", "もういい", "いいです", "結構です", "けっこうです",
    ],
    # polite refusals that can read as mild interest (Growth / soft-no)
    "soft_refusal": [
        "考えておきます", "検討します", "また今度", "今は", "ちょっと", "難しい", "厳しい",
        "忙しい", "大丈夫です",
    ],
    # backchannels that mean "I'm listening", not "yes / agreed"
    "backchannel": [
        "はい", "ええ", "うん", "なるほど", "そうですね", "ふむ",
    ],
    # explicit negative / churn markers (easier cases, still worth a flag)
    "explicit_negative": [
        "怒", "最悪", "ひどい", "二度と", "解約", "キャンセル", "返金", "クレーム",
    ],
}

_FLAG_ORDER = list(AMBIGUOUS_PHRASES.keys())


@dataclass
class LexicalFeatures:
    reassurance_or_frustration: float = 0.0
    soft_refusal: float = 0.0
    backchannel: float = 0.0
    explicit_negative: float = 0.0
    char_len: float = 0.0
    token_len: float = 0.0
    ends_with_period: float = 0.0  # curtness proxy: short + terminal punctuation

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.reassurance_or_frustration,
                self.soft_refusal,
                self.backchannel,
                self.explicit_negative,
                self.char_len,
                self.token_len,
                self.ends_with_period,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def feature_names() -> List[str]:
        return [
            "lex_reassurance_or_frustration",
            "lex_soft_refusal",
            "lex_backchannel",
            "lex_explicit_negative",
            "lex_char_len",
            "lex_token_len",
            "lex_ends_with_period",
        ]


def lexical_features(text: str) -> LexicalFeatures:
    """Compute the interpretable lexical flags for one utterance."""
    t = (text or "").strip()
    feats = LexicalFeatures()
    for key in _FLAG_ORDER:
        hit = any(p in t for p in AMBIGUOUS_PHRASES[key])
        setattr(feats, key, 1.0 if hit else 0.0)
    feats.char_len = float(len(t))
    feats.token_len = float(len(t.split()))
    # Very short utterance ending in a hard stop — a curtness signal that pairs
    # with flat prosody in the "clipped 大丈夫です" case.
    feats.ends_with_period = 1.0 if (len(t) <= 8 and t.endswith(("。", ".", "！", "!"))) else 0.0
    return feats


class TextEncoder:
    """Sentence-embedding wrapper (multilingual E5) with a graceful fallback.

    If ``sentence-transformers`` or the network is unavailable, falls back to a
    deterministic hashing embedding so the rest of the pipeline (and the tests)
    still run — clearly worse, but never a hard crash.
    """

    def __init__(self, model_name: str, device: str = "cpu", cache_dir: Optional[str] = None):
        self.model_name = model_name
        self.device = device
        self.cache_dir = cache_dir
        self._model = None
        self._dim: Optional[int] = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("loading text embedder '%s' on %s", self.model_name, self.device)
            self._model = SentenceTransformer(
                self.model_name, device=self.device, cache_folder=self.cache_dir
            )
            # method was renamed in recent sentence-transformers; try new name first
            try:
                self._dim = self._model.get_embedding_dimension()
            except AttributeError:
                self._dim = self._model.get_sentence_embedding_dimension()
        except Exception as exc:
            logger.warning(
                "sentence-transformers unavailable (%s); using hashing fallback", exc
            )
            self._model = "hash"
            self._dim = 256

    @property
    def dim(self) -> int:
        self._ensure_loaded()
        return int(self._dim)

    def encode(self, texts: Sequence[str], is_query: bool = True) -> np.ndarray:
        """Return an ``(n, dim)`` float32 embedding matrix.

        E5 expects a ``"query: "`` / ``"passage: "`` prefix; we use ``query`` for
        single utterances being classified.
        """
        self._ensure_loaded()
        texts = [t if t is not None else "" for t in texts]
        if self._model == "hash":
            return np.vstack([self._hash_embed(t) for t in texts])
        prefix = "query: " if is_query else "passage: "
        emb = self._model.encode(
            [prefix + t for t in texts],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return emb.astype(np.float32)

    def _hash_embed(self, text: str) -> np.ndarray:
        """Deterministic bag-of-character-ngrams hashing embedding (fallback)."""
        vec = np.zeros(self._dim, dtype=np.float32)
        t = text or ""
        for n in (1, 2, 3):
            for i in range(len(t) - n + 1):
                h = hash(t[i : i + n]) % self._dim
                vec[h] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec
