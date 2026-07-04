"""OneInbox emotion-confidence handoff layer.

A production-oriented reference implementation of the pipeline described in the
proposal: it recovers the prosodic signal STT discards, fuses it with the
transcript into a confidence-scored intent, and uses a transparent confidence
gate to decide when a Japanese voice agent should *proceed*, *ask one clarifying
question*, or *hand off to a human* — with every low-confidence event logged for
Analytics.

Typical usage (see ``notebooks/oneinbox_handoff_kaggle.ipynb``)::

    from oneinbox_handoff import Config, HandoffPipeline, FusionClassifier
    cfg = Config(jvnv_root="/kaggle/input/jvnv")
    fusion = FusionClassifier.load(cfg.artifacts_dir / "fusion.joblib")
    pipe = HandoffPipeline(cfg, fusion)
    trace = pipe.process("/path/to/utterance.wav")
    print(trace.decision.action, trace.reply)
"""

from __future__ import annotations

from .config import Config
from .gate import Action, GateDecision, decide, naive_decision
from .fusion import FusionClassifier, IntentPrediction, assemble_batch, assemble_features
from .prosody import ProsodyFeatures, extract_prosody, extract_prosody_batch
from .text_features import TextEncoder, lexical_features
from .pipeline import HandoffPipeline, PipelineTrace

__all__ = [
    "Config",
    "Action",
    "GateDecision",
    "decide",
    "naive_decision",
    "FusionClassifier",
    "IntentPrediction",
    "assemble_features",
    "assemble_batch",
    "ProsodyFeatures",
    "extract_prosody",
    "extract_prosody_batch",
    "TextEncoder",
    "lexical_features",
    "HandoffPipeline",
    "PipelineTrace",
]

__version__ = "0.1.0"
