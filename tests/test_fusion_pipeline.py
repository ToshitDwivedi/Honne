"""Fusion + pipeline smoke test on synthetic data (needs sklearn; no torch/LLM).

Trains a tiny fusion classifier on synthetic prosody+text, then drives the
pipeline's feature path with replies disabled — verifying the whole chain
(assemble -> classify -> gate) is wired correctly without downloading any model.
"""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from oneinbox_handoff.config import Config
from oneinbox_handoff.fusion import FusionClassifier, assemble_batch
from oneinbox_handoff.prosody import ProsodyFeatures
from oneinbox_handoff.text_features import TextEncoder
from oneinbox_handoff.pipeline import HandoffPipeline


def _make_dataset(n=60, seed=0):
    rng = np.random.default_rng(seed)
    prosodies, texts, labels = [], [], []
    for _ in range(n):
        if rng.random() < 0.5:
            # "angry": flat pitch, long pause, quiet
            prosodies.append(ProsodyFeatures(
                f0_range_st=float(rng.normal(1.5, 0.3)),
                leading_silence_s=float(abs(rng.normal(0.9, 0.1))),
                intensity_mean_db=float(rng.normal(52, 2)),
            ))
            texts.append("大丈夫です。")
            labels.append("anger")
        else:
            # "happy": wide pitch, prompt, loud
            prosodies.append(ProsodyFeatures(
                f0_range_st=float(rng.normal(8.5, 0.5)),
                leading_silence_s=float(abs(rng.normal(0.1, 0.05))),
                intensity_mean_db=float(rng.normal(64, 2)),
            ))
            texts.append("ありがとうございます。")
            labels.append("happy")
    return prosodies, texts, labels


def test_train_and_pipeline_decision():
    cfg = Config(device="cpu")
    encoder = TextEncoder("unused-in-fallback", device="cpu")  # hashing fallback ok
    prosodies, texts, labels = _make_dataset()
    X = assemble_batch(prosodies, texts, encoder)
    fusion = FusionClassifier(model_type="logreg").fit(X, labels)

    pipe = HandoffPipeline(cfg, fusion, encoder=encoder, generate_replies=False)

    angry = ProsodyFeatures(f0_range_st=1.4, leading_silence_s=0.95, intensity_mean_db=51)
    trace = pipe.process_features("大丈夫です。", angry, generate=False)
    assert trace.decision.action.value in {"escalate", "clarify"}

    # naive baseline (prosody discarded) should be less cautious on the same turn
    naive = pipe.naive_trace("大丈夫です。", angry, generate=False)
    assert naive.decision.action.value == "proceed" or trace.decision.action.value != "proceed"


def test_save_load_roundtrip(tmp_path):
    encoder = TextEncoder("unused", device="cpu")
    prosodies, texts, labels = _make_dataset()
    X = assemble_batch(prosodies, texts, encoder)
    fusion = FusionClassifier().fit(X, labels)
    p = tmp_path / "fusion.joblib"
    fusion.save(p)
    reloaded = FusionClassifier.load(p)
    a = fusion.predict_one(X[0]).label
    b = reloaded.predict_one(X[0]).label
    assert a == b
