"""Fusion layer: 'what was said' (text) + 'how it was said' (prosody) -> intent.

This is intentionally a *small* model. The heavy lifting of understanding
Japanese is done upstream by the embedding model and downstream by the LLM; the
fusion layer's only job is to combine the two channels into a single
**confidence-scored** emotion/intent distribution that the gate can act on.

Design choices that matter for the pitch:

- **Late fusion of interpretable + dense features.** We concatenate the prosody
  vector, the interpretable lexical flags, and the dense sentence embedding,
  standardise them, and fit a calibrated linear (or shallow MLP) classifier. A
  linear model keeps the prosody contributions inspectable — you can show *which
  acoustic feature moved the decision*.
- **Calibrated probabilities.** The gate keys off confidence, so the numbers
  have to mean something. We wrap the base estimator in isotonic/sigmoid
  calibration so "0.38 confidence" is honest, not just an un-normalised score.
- **Serialisable.** ``save``/``load`` via joblib so training happens once in the
  notebook and inference is a cheap reload.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .logging_utils import get_logger
from .prosody import ProsodyFeatures
from .text_features import LexicalFeatures, TextEncoder, lexical_features

logger = get_logger("fusion")


@dataclass
class IntentPrediction:
    """Fusion output for one utterance."""

    label: str                       # argmax emotion/intent
    confidence: float                # calibrated probability of ``label``
    proba: Dict[str, float]          # full distribution
    entropy: float                   # normalised entropy in [0, 1]; 1 == maximal doubt

    def negative_mass(self, negative_labels: Sequence[str]) -> float:
        """Summed probability on the labels the gate treats as churn/CSAT risk."""
        return float(sum(self.proba.get(l, 0.0) for l in negative_labels))


def assemble_features(
    prosody: ProsodyFeatures,
    text: str,
    encoder: TextEncoder,
    text_embedding: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Concatenate [prosody | lexical | text-embedding] for one utterance."""
    p = prosody.to_vector()
    lex = lexical_features(text).to_vector()
    if text_embedding is None:
        text_embedding = encoder.encode([text])[0]
    return np.concatenate([p, lex, np.asarray(text_embedding, dtype=np.float32)])


def assemble_batch(
    prosodies: Sequence[ProsodyFeatures],
    texts: Sequence[str],
    encoder: TextEncoder,
) -> np.ndarray:
    """Vectorised feature assembly with a single batched embedding call."""
    assert len(prosodies) == len(texts), "prosody/text length mismatch"
    embeddings = encoder.encode(list(texts))  # one batched call, big speedup
    rows = [
        assemble_features(p, t, encoder, text_embedding=e)
        for p, t, e in zip(prosodies, texts, embeddings)
    ]
    return np.vstack(rows) if rows else np.zeros((0, 0), dtype=np.float32)


def feature_names(embedding_dim: int) -> List[str]:
    """Names for the assembled feature vector (for coefficient inspection)."""
    return (
        ProsodyFeatures.feature_names()
        + LexicalFeatures.feature_names()
        + [f"emb_{i}" for i in range(embedding_dim)]
    )


class FusionClassifier:
    """Calibrated late-fusion classifier over assembled features."""

    def __init__(self, model_type: str = "logreg", seed: int = 42,
                 text_pca_components: int = 48):
        self.model_type = model_type
        self.seed = seed
        # Compress the (large) text embedding to this many PCA comps so the ~24
        # interpretable prosody/lexical features aren't numerically drowned by
        # ~768 embedding dims. This is what lets prosody actually move the
        # decision — e.g. separate two identical 大丈夫です transcripts. Set to
        # 0 to disable and use the raw embedding.
        self.text_pca_components = text_pca_components
        self.model = None                 # fitted sklearn estimator (calibrated)
        self.labels_: List[str] = []
        self.embedding_dim: Optional[int] = None
        self.n_struct: int = len(ProsodyFeatures.feature_names()) + len(
            LexicalFeatures.feature_names()
        )

    # -- training -------------------------------------------------------
    def _make_base(self):
        if self.model_type == "mlp":
            from sklearn.neural_network import MLPClassifier

            return MLPClassifier(
                hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=400,
                random_state=self.seed, early_stopping=True,
            )
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            C=1.0, max_iter=2000,
            class_weight="balanced",  # emotion corpora are imbalanced
            random_state=self.seed,
        )

    def _build_estimator(self, emb_dim: int, n_samples: int):
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        base = self._make_base()
        # PCA n_components must not exceed the samples seen in any CV fold during
        # calibration (~n_samples * 2/3 for cv=3). Cap conservatively so small
        # datasets (and the tests) don't blow up.
        sample_cap = max(2, int(n_samples * 0.5))
        n_comp = min(self.text_pca_components, emb_dim, sample_cap) if (
            self.text_pca_components and emb_dim > 0) else 0
        if n_comp and n_comp < emb_dim:
            # Balance the two channels: scale structural features on their own,
            # and scale+compress the embedding block, then concatenate.
            from sklearn.compose import ColumnTransformer
            from sklearn.decomposition import PCA

            struct_idx = list(range(self.n_struct))
            emb_idx = list(range(self.n_struct, self.n_struct + emb_dim))
            emb_pipe = Pipeline([
                ("emb_scale", StandardScaler()),
                ("emb_pca", PCA(n_components=n_comp, random_state=self.seed)),
            ])
            pre = ColumnTransformer([
                ("struct", StandardScaler(), struct_idx),  # kept FIRST -> coef order stable
                ("emb", emb_pipe, emb_idx),
            ])
            return Pipeline([("pre", pre), ("clf", base)])
        return Pipeline([("scaler", StandardScaler()), ("clf", base)])

    def fit(self, X: np.ndarray, y: Sequence[str], calibrate: bool = True) -> "FusionClassifier":
        from sklearn.calibration import CalibratedClassifierCV

        y = np.asarray(y)
        self.labels_ = sorted(set(y.tolist()))
        self.embedding_dim = X.shape[1] - self.n_struct
        estimator = self._build_estimator(self.embedding_dim, X.shape[0])

        n_min = int(np.min(np.bincount([self.labels_.index(v) for v in y])))
        if calibrate and n_min >= 3:
            # cv folds cannot exceed the smallest class count.
            cv = min(3, n_min)
            method = "isotonic" if n_min >= 10 else "sigmoid"
            logger.info("fitting calibrated %s (cv=%d, method=%s)", self.model_type, cv, method)
            self.model = CalibratedClassifierCV(estimator, method=method, cv=cv)
        else:
            logger.info("fitting %s without calibration (too few samples/class)", self.model_type)
            self.model = estimator
        self.model.fit(X, y)
        return self

    # -- inference ------------------------------------------------------
    def _proba(self, X: np.ndarray) -> np.ndarray:
        proba = self.model.predict_proba(X)
        # Align columns to self.labels_ order (calibration keeps classes_).
        classes = list(self.model.classes_)
        idx = [classes.index(l) for l in self.labels_]
        return proba[:, idx]

    def predict_with_confidence(self, X: np.ndarray) -> List[IntentPrediction]:
        if self.model is None:
            raise RuntimeError("classifier is not fitted / loaded")
        X = np.atleast_2d(X)
        proba = self._proba(X)
        preds: List[IntentPrediction] = []
        n_labels = len(self.labels_)
        max_entropy = np.log(n_labels) if n_labels > 1 else 1.0
        for row in proba:
            top = int(np.argmax(row))
            dist = {l: float(p) for l, p in zip(self.labels_, row)}
            ent = float(-np.sum(row * np.log(row + 1e-12)) / max_entropy)
            preds.append(
                IntentPrediction(
                    label=self.labels_[top],
                    confidence=float(row[top]),
                    proba=dist,
                    entropy=ent,
                )
            )
        return preds

    def predict_one(self, x: np.ndarray) -> IntentPrediction:
        return self.predict_with_confidence(np.atleast_2d(x))[0]

    # -- persistence ----------------------------------------------------
    def save(self, path: str | Path) -> None:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "labels_": self.labels_,
                "embedding_dim": self.embedding_dim,
                "model_type": self.model_type,
                "seed": self.seed,
            },
            path,
        )
        logger.info("saved fusion classifier -> %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "FusionClassifier":
        import joblib

        blob = joblib.load(path)
        obj = cls(model_type=blob.get("model_type", "logreg"), seed=blob.get("seed", 42))
        obj.model = blob["model"]
        obj.labels_ = blob["labels_"]
        obj.embedding_dim = blob["embedding_dim"]
        logger.info("loaded fusion classifier <- %s", path)
        return obj

    # -- interpretability ----------------------------------------------
    def top_prosody_coefficients(
        self, k: int = 8, include_embeddings: bool = False
    ) -> Optional[List[Tuple[str, str, float]]]:
        """Return (label, feature_name, coef) for the most influential features.

        Only meaningful for the linear model; used in the notebook to *show* that
        prosodic features — not just text — drive escalation decisions. By default
        embedding dims are excluded so the interpretable prosody/lexical features
        always surface (there are ~768 embedding dims that would otherwise crowd
        the top-k).
        """
        if self.model_type != "logreg" or self.embedding_dim is None:
            return None
        try:
            # Reach through calibration -> pipeline -> LogisticRegression.
            if hasattr(self.model, "calibrated_classifiers_"):
                pipe = self.model.calibrated_classifiers_[0].estimator
            else:
                pipe = self.model
            clf = pipe.named_steps["clf"]
            coefs = clf.coef_
            # The structural (prosody + lexical) features are always the FIRST
            # ``n_struct`` columns of the transformed space (ColumnTransformer
            # keeps them first; PCA'd embedding comps follow and aren't named).
            struct_names = (ProsodyFeatures.feature_names()
                            + LexicalFeatures.feature_names())
            n_struct = min(self.n_struct, coefs.shape[1])
            out: List[Tuple[str, str, float]] = []
            for ci, label in enumerate(clf.classes_):
                row = coefs[ci] if coefs.shape[0] > 1 else coefs[0]
                struct_row = row[:n_struct]
                order = np.argsort(-np.abs(struct_row))
                for j in order[:k]:
                    out.append((str(label), struct_names[j], float(struct_row[j])))
            return out
        except Exception as exc:  # pragma: no cover
            logger.debug("coef inspection failed: %s", exc)
            return None
