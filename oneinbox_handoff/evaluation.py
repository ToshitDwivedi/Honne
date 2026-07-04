"""Metrics that make the pitch defensible.

Three families of numbers, mapping directly onto the validation strategy doc:

1. **Benchmark accuracy on native-labelled audio** (JVNV): standard
   classification metrics + confusion matrix, plus the project-specific
   *escalation recall* — of the utterances a native annotator labelled negative,
   what fraction did the confidence-gate route to a human?

2. **Silent frustration rate**: the headline metric OneInbox can't currently
   compute. Over a set of pipeline traces, the share of would-be-auto-resolved
   turns that actually carried a low-confidence negative signal — i.e. tickets a
   transcript-only system closes silently but this layer flags.

3. **Ensemble agreement**: run the same utterance through several independent
   judges; treat disagreement itself as a calibrated ambiguity signal, mirroring
   the gate.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import Config
from .fusion import FusionClassifier, IntentPrediction
from .gate import Action, decide, naive_decision
from .logging_utils import get_logger

logger = get_logger("eval")


@dataclass
class BenchmarkReport:
    accuracy: float
    macro_f1: float
    labels: List[str]
    confusion: np.ndarray                 # rows = true, cols = pred
    per_class_f1: Dict[str, float]
    escalation_recall: float              # recall on negative-emotion utterances
    n: int

    def pretty(self) -> str:
        lines = [
            f"n={self.n}  accuracy={self.accuracy:.3f}  macro-F1={self.macro_f1:.3f}",
            f"escalation recall on negatives={self.escalation_recall:.3f}",
            "per-class F1: " + ", ".join(f"{k}={v:.2f}" for k, v in self.per_class_f1.items()),
        ]
        return "\n".join(lines)


def benchmark_fusion(
    fusion: FusionClassifier,
    X: np.ndarray,
    y_true: Sequence[str],
    config: Config,
) -> BenchmarkReport:
    """Evaluate the fusion classifier + gate against native-labelled ground truth."""
    from sklearn.metrics import confusion_matrix, f1_score

    preds: List[IntentPrediction] = fusion.predict_with_confidence(X)
    y_pred = [p.label for p in preds]
    labels = fusion.labels_

    acc = float(np.mean([a == b for a, b in zip(y_true, y_pred)]))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_f1 = {l: float(v) for l, v in zip(labels, per_class)}
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Escalation recall: among truly-negative utterances, how many did the gate
    # route away from auto-resolution (escalate OR clarify — i.e. NOT proceed)?
    neg = set(config.negative_emotions)
    caught, total_neg = 0, 0
    for pred, truth in zip(preds, y_true):
        if truth in neg:
            total_neg += 1
            action = decide(pred, config).action
            if action in (Action.ESCALATE, Action.CLARIFY):
                caught += 1
    esc_recall = caught / total_neg if total_neg else 0.0

    report = BenchmarkReport(
        accuracy=acc, macro_f1=macro_f1, labels=labels, confusion=cm,
        per_class_f1=per_class_f1, escalation_recall=esc_recall, n=len(y_true),
    )
    logger.info("benchmark: %s", report.pretty().replace("\n", " | "))
    return report


def compare_gated_vs_naive(
    fusion: FusionClassifier,
    X: np.ndarray,
    y_true: Sequence[str],
    config: Config,
) -> Dict[str, float]:
    """Head-to-head on the same inputs: how many truly-negative utterances does
    each policy catch, and how many does the naive policy silently resolve?
    """
    neg = set(config.negative_emotions)
    preds = fusion.predict_with_confidence(X)
    gated_caught = naive_caught = total_neg = 0
    silently_resolved = 0
    for pred, truth in zip(preds, y_true):
        if truth not in neg:
            continue
        total_neg += 1
        g = decide(pred, config).action
        n = naive_decision(pred, config).action
        if g != Action.PROCEED:
            gated_caught += 1
        if n != Action.PROCEED:
            naive_caught += 1
        elif g != Action.PROCEED:
            # naive proceeds but gated catches -> a silent miss the layer fixes
            silently_resolved += 1
    return {
        "total_negative": total_neg,
        "gated_caught": gated_caught,
        "naive_caught": naive_caught,
        "gated_recall": gated_caught / total_neg if total_neg else 0.0,
        "naive_recall": naive_caught / total_neg if total_neg else 0.0,
        "silent_misses_recovered": silently_resolved,
    }


def silent_frustration_rate(traces) -> float:
    """Share of turns carrying a low-confidence negative signal.

    'traces' is any iterable of objects exposing ``.decision.is_silent_risk``
    (our :class:`~oneinbox_handoff.pipeline.PipelineTrace`). This is the metric
    OneInbox has never been able to compute because the naive pipeline discards
    the signal needed for it.
    """
    traces = list(traces)
    if not traces:
        return 0.0
    flagged = sum(1 for t in traces if t.decision.is_silent_risk)
    rate = flagged / len(traces)
    logger.info("silent frustration rate: %d/%d = %.1f%%", flagged, len(traces), 100 * rate)
    return rate


# ---------------------------------------------------------------------------
# Ensemble agreement (model-based ambiguity signal)
# ---------------------------------------------------------------------------

@dataclass
class EnsembleResult:
    utterance: str
    votes: Dict[str, str]                 # judge_name -> label
    majority: str
    agreement: float                      # fraction agreeing with the majority
    is_ambiguous: bool                    # agreement below threshold


def ensemble_agreement(
    utterance: str,
    judges: Dict[str, Dict[str, object]],
    ambiguity_threshold: float = 0.67,
) -> EnsembleResult:
    """Combine several judges' verdicts on one utterance.

    ``judges`` maps a name to the dict returned by
    :meth:`~oneinbox_handoff.llm.HandoffLLM.judge_sentiment` (or any dict with a
    ``"label"`` key). Low agreement -> the utterance is genuinely ambiguous even
    to independent models, which *supports* the core argument: some things need a
    human, not a smarter guess.
    """
    votes = {name: str(v.get("label")) for name, v in judges.items()}
    tally = Counter(votes.values())
    majority, count = tally.most_common(1)[0]
    agreement = count / len(votes) if votes else 0.0
    return EnsembleResult(
        utterance=utterance,
        votes=votes,
        majority=majority,
        agreement=agreement,
        is_ambiguous=agreement < ambiguity_threshold,
    )
