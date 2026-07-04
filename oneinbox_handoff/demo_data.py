"""Curated demo snippets — the story you tell live in the room.

These are the hand-built exchanges from the proposal: the *same transcript*
(大丈夫です, 考えておきます, はい, ...) paired with *different prosody*, producing
*different correct actions*. Each snippet carries a synthetic
:class:`ProsodyFeatures` built from a described acoustic cue, so the demo runs
with **no audio file required** — useful for the recruiter conversation and for
the before/after comparison where the point is precisely that the transcript is
identical.

For the *rigorous* numbers you use real labelled audio (JVNV); these snippets are
for narrative clarity, and each is tagged with the reading a native speaker would
give so the demo's claims are auditable, not asserted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .prosody import ProsodyFeatures


@dataclass
class DemoSnippet:
    transcript: str
    prosody_cue: str                      # human description of how it was said
    prosody: ProsodyFeatures              # synthetic features matching the cue
    gold_meaning: str                     # native-speaker reading (ground truth)
    gold_action: str                      # expected gate action
    product: str                          # "Support" | "Growth"
    history: List[Dict[str, str]] = field(default_factory=list)
    note: str = ""


def _flat_frustrated() -> ProsodyFeatures:
    """Flat pitch, long pre-answer pause, quiet, clipped — suppressed anger."""
    return ProsodyFeatures(
        duration_s=1.1, f0_mean=180, f0_std=6, f0_min=176, f0_max=188,
        f0_range_st=1.1, f0_slope=-4.0, voiced_fraction=0.7,
        intensity_mean_db=52, intensity_std_db=3, intensity_range_db=9,
        leading_silence_s=0.9, longest_pause_s=0.4, pause_ratio=0.35,
        speech_rate_wps=2.0, articulation_rate_wps=3.0,
        jitter_local=0.008, shimmer_local=0.05, hnr_db=14,
    )


def _warm_genuine() -> ProsodyFeatures:
    """Bright, moving pitch, prompt, normal energy — genuinely fine."""
    return ProsodyFeatures(
        duration_s=1.0, f0_mean=210, f0_std=28, f0_min=170, f0_max=280,
        f0_range_st=8.6, f0_slope=6.0, voiced_fraction=0.85,
        intensity_mean_db=64, intensity_std_db=6, intensity_range_db=18,
        leading_silence_s=0.15, longest_pause_s=0.1, pause_ratio=0.08,
        speech_rate_wps=4.2, articulation_rate_wps=4.6,
        jitter_local=0.004, shimmer_local=0.03, hnr_db=20,
    )


def _hesitant_soft_no() -> ProsodyFeatures:
    """Long hesitation, trailing-off, falling pitch — polite refusal."""
    return ProsodyFeatures(
        duration_s=1.6, f0_mean=195, f0_std=14, f0_min=170, f0_max=230,
        f0_range_st=5.2, f0_slope=-9.0, voiced_fraction=0.6,
        intensity_mean_db=57, intensity_std_db=5, intensity_range_db=14,
        leading_silence_s=0.7, longest_pause_s=0.8, pause_ratio=0.4,
        speech_rate_wps=1.8, articulation_rate_wps=3.2,
        jitter_local=0.012, shimmer_local=0.06, hnr_db=16,
    )


def _neutral_backchannel() -> ProsodyFeatures:
    """Short, level, prompt — 'I'm listening', not agreement."""
    return ProsodyFeatures(
        duration_s=0.4, f0_mean=200, f0_std=10, f0_min=188, f0_max=214,
        f0_range_st=2.3, f0_slope=0.5, voiced_fraction=0.8,
        intensity_mean_db=60, intensity_std_db=4, intensity_range_db=8,
        leading_silence_s=0.1, longest_pause_s=0.0, pause_ratio=0.05,
        speech_rate_wps=2.5, articulation_rate_wps=2.6,
        jitter_local=0.006, shimmer_local=0.04, hnr_db=19,
    )


def _jitter(pf: ProsodyFeatures, rng) -> ProsodyFeatures:
    """Return a lightly perturbed copy of a prosody profile (data augmentation)."""
    import dataclasses

    d = {f.name: getattr(pf, f.name) for f in dataclasses.fields(pf)}
    for k in ("f0_range_st", "leading_silence_s", "intensity_mean_db", "speech_rate_wps",
              "longest_pause_s", "f0_mean"):
        d[k] = float(d[k] * rng.normal(1.0, 0.08))
    return ProsodyFeatures(**d)


def ambiguous_phrase_trainset(n: int = 40, seed: int = 7):
    """A small labelled *ambiguous-phrase* set — the core escalation-blindness signal.

    This is the concrete realisation of the proposal's "20-30 labelled snippet
    set": the same transcript paired with **different prosody profiles and
    different labels**, so the fusion model learns that prosody — not the words —
    decides the reading. Appending this to the emotion corpus (JVNV *or* the
    synthetic fallback) is what makes the two 大丈夫です cases diverge; without it
    the model never sees the phrase under conflicting prosody and can't learn to
    disambiguate it.

    In production these rows would be mined from real calls and labelled by a
    native speaker; here they're generated from the described acoustic profiles.

    Returns ``(prosodies, texts, labels)`` ready to concatenate into training.
    Note: backchannels like はい are deliberately *excluded* so they remain
    genuinely low-confidence at inference and exercise the gate's clarify path.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    # (phrase, prosody-profile builder, label) — each phrase appears >1 way.
    recipe = [
        ("大丈夫です。", _flat_frustrated, "sad"),      # clipped/flat -> frustrated
        ("大丈夫です。", _warm_genuine, "happy"),        # bright/prompt -> genuinely fine
        ("結構です。", _flat_frustrated, "sad"),         # curt refusal
        ("結構です。", _warm_genuine, "happy"),          # polite "no thanks", benign
        ("考えておきます。", _hesitant_soft_no, "sad"),   # hesitant -> soft-no (negative)
        ("大丈夫ですか？", _warm_genuine, "neutral"),     # a genuine question, neutral
    ]
    P, T, Y = [], [], []
    for phrase, builder, label in recipe:
        for _ in range(n):
            P.append(_jitter(builder(), rng))
            T.append(phrase)
            Y.append(label)
    return P, T, Y


def demo_snippets() -> List[DemoSnippet]:
    """The canonical demo set used in the notebook's before/after section."""
    apology = {"role": "assistant", "content": "申し訳ございません。少しお時間をいただいております。"}
    sales = {"role": "assistant", "content": "こちらのプラン、来月からご利用いただけますが、いかがでしょうか。"}

    return [
        DemoSnippet(
            transcript="大丈夫です。",
            prosody_cue="flat pitch (1.1 st range), 0.9s pause before answering, quiet, clipped",
            prosody=_flat_frustrated(),
            gold_meaning="Actually frustrated / disengaging — NOT fine",
            gold_action="escalate",
            product="Support",
            history=[apology],
            note="Identical transcript to the warm case; only prosody separates them.",
        ),
        DemoSnippet(
            transcript="大丈夫です。",
            prosody_cue="bright moving pitch (8.6 st), immediate, normal energy",
            prosody=_warm_genuine(),
            gold_meaning="Genuinely fine — take your time",
            gold_action="proceed",
            product="Support",
            history=[apology],
            note="Same words, benign prosody -> proceeding is correct.",
        ),
        DemoSnippet(
            transcript="考えておきます。",
            prosody_cue="0.7s hesitation, falling pitch, trailing off, slow",
            prosody=_hesitant_soft_no(),
            gold_meaning="Polite decline (soft-no), unlikely to convert",
            gold_action="escalate",
            product="Growth",
            history=[sales],
            note="Naive SDR reads this as interest and books a follow-up; it's a no.",
        ),
        DemoSnippet(
            transcript="はい。",
            prosody_cue="short, level, prompt backchannel",
            prosody=_neutral_backchannel(),
            gold_meaning="'I'm listening' — not agreement/consent",
            gold_action="clarify",
            product="Growth",
            history=[sales],
            note="Backchannel misread as 'yes' is a classic false-positive conversion.",
        ),
    ]
