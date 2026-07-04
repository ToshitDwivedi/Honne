"""Confidence gate: the policy that turns a probability into an action.

This is the mechanism the whole proposal argues for. Given the fusion layer's
confidence-scored intent, the gate chooses one of three actions:

- **proceed**   — the AI is sure enough; answer / resolve / close normally.
- **clarify**   — the AI is unsure but there's no clear negative lean; ask ONE
                  clarifying question instead of silently guessing.
- **escalate**  — the AI is unsure *and* the read leans negative; hand off to a
                  human and tag the ticket "silent-frustration risk".

The gate is deliberately rule-based and transparent. In a trust/audit product
you want the escalation policy to be readable and tunable by a human operator,
not buried inside a network. Every decision carries its ``reason`` so it can be
logged to the Analytics layer and explained after the fact.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Sequence

from .config import Config
from .fusion import IntentPrediction


class Action(str, Enum):
    PROCEED = "proceed"
    CLARIFY = "clarify"
    ESCALATE = "escalate"


@dataclass
class GateDecision:
    action: Action
    reason: str
    confidence: float
    sentiment: str
    negative_mass: float
    entropy: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["action"] = self.action.value
        return d

    @property
    def is_silent_risk(self) -> bool:
        """True when we escalated because of a *quiet* negative signal.

        This is exactly the population the 'silent frustration rate' metric
        counts — low confidence + negative lean that a transcript-only system
        would have waved through.
        """
        return self.action == Action.ESCALATE


def decide(pred: IntentPrediction, config: Config) -> GateDecision:
    """Apply the confidence-gate policy to one fusion prediction."""
    neg_mass = pred.negative_mass(config.negative_emotions)
    leans_negative = (
        pred.label in config.negative_emotions or neg_mass >= config.negative_mass_threshold
    )

    if pred.confidence >= config.proceed_threshold:
        # Confident. But if it's confidently negative, that's still a human's
        # job — a clearly angry customer shouldn't be handled by the bot either.
        if pred.label in config.negative_emotions and pred.confidence >= config.proceed_threshold:
            return GateDecision(
                action=Action.ESCALATE,
                reason=f"confident negative read ({pred.label} @ {pred.confidence:.2f})",
                confidence=pred.confidence,
                sentiment=pred.label,
                negative_mass=neg_mass,
                entropy=pred.entropy,
            )
        return GateDecision(
            action=Action.PROCEED,
            reason=f"confident ({pred.label} @ {pred.confidence:.2f} >= {config.proceed_threshold})",
            confidence=pred.confidence,
            sentiment=pred.label,
            negative_mass=neg_mass,
            entropy=pred.entropy,
        )

    # Low / medium confidence below the proceed bar.
    if pred.confidence < config.escalate_threshold and leans_negative:
        return GateDecision(
            action=Action.ESCALATE,
            reason=(
                f"low confidence ({pred.confidence:.2f}) with negative lean "
                f"(neg mass {neg_mass:.2f}) -> silent-frustration risk"
            ),
            confidence=pred.confidence,
            sentiment=pred.label,
            negative_mass=neg_mass,
            entropy=pred.entropy,
        )

    # Unsure but not clearly negative -> ask one question rather than guess.
    return GateDecision(
        action=Action.CLARIFY,
        reason=(
            f"uncertain ({pred.confidence:.2f} < {config.proceed_threshold}); "
            f"ask one clarifying question"
        ),
        confidence=pred.confidence,
        sentiment=pred.label,
        negative_mass=neg_mass,
        entropy=pred.entropy,
    )


def naive_decision(pred: IntentPrediction, config: Config) -> GateDecision:
    """The *baseline* a transcript-only system implements: always proceed unless
    the top label is explicitly, confidently negative.

    Used for the before/after comparison. It has no notion of "unsure", so it
    silently resolves exactly the ambiguous cases the gated version catches.
    """
    if pred.label in config.negative_emotions and pred.confidence >= config.proceed_threshold:
        action, reason = Action.ESCALATE, "explicit strong negative"
    else:
        action, reason = Action.PROCEED, "no explicit strong negative -> resolve"
    return GateDecision(
        action=action,
        reason=reason,
        confidence=pred.confidence,
        sentiment=pred.label,
        negative_mass=pred.negative_mass(config.negative_emotions),
        entropy=pred.entropy,
    )
