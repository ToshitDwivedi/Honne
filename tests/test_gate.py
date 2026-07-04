"""Gate policy tests — pure logic, no heavy deps."""

from oneinbox_handoff.config import Config
from oneinbox_handoff.fusion import IntentPrediction
from oneinbox_handoff.gate import Action, decide, naive_decision


def _pred(label, conf, proba):
    n = len(proba)
    import math

    ent = -sum(p * math.log(p + 1e-12) for p in proba.values()) / math.log(n)
    return IntentPrediction(label=label, confidence=conf, proba=proba, entropy=ent)


def test_confident_neutral_proceeds():
    cfg = Config()
    pred = _pred("neutral", 0.82, {"neutral": 0.82, "sad": 0.10, "anger": 0.08})
    assert decide(pred, cfg).action == Action.PROCEED


def test_low_confidence_negative_escalates():
    cfg = Config()
    # unsure, but mass sits on negative emotions -> silent-frustration risk
    pred = _pred("sad", 0.40, {"sad": 0.40, "anger": 0.30, "neutral": 0.30})
    d = decide(pred, cfg)
    assert d.action == Action.ESCALATE
    assert d.is_silent_risk


def test_low_confidence_non_negative_clarifies():
    cfg = Config()
    pred = _pred("happy", 0.50, {"happy": 0.50, "surprise": 0.30, "neutral": 0.20})
    assert decide(pred, cfg).action == Action.CLARIFY


def test_confident_negative_still_escalates():
    cfg = Config()
    pred = _pred("anger", 0.90, {"anger": 0.90, "neutral": 0.06, "sad": 0.04})
    assert decide(pred, cfg).action == Action.ESCALATE


def test_naive_proceeds_on_ambiguous_negative():
    """The whole point: the naive baseline silently resolves the case the gate
    escalates."""
    cfg = Config()
    pred = _pred("sad", 0.40, {"sad": 0.40, "anger": 0.30, "neutral": 0.30})
    assert naive_decision(pred, cfg).action == Action.PROCEED
    assert decide(pred, cfg).action == Action.ESCALATE
