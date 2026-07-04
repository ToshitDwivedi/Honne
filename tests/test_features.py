"""Feature-layer tests: lexical flags (pure) and prosody on a synthetic tone."""

import numpy as np
import pytest

from oneinbox_handoff.text_features import lexical_features, LexicalFeatures
from oneinbox_handoff.prosody import ProsodyFeatures


def test_lexical_flags_fire_on_ambiguous_phrase():
    f = lexical_features("大丈夫です。")
    assert f.reassurance_or_frustration == 1.0
    # short + terminal punctuation -> curtness proxy
    assert f.ends_with_period == 1.0


def test_lexical_backchannel():
    assert lexical_features("はい").backchannel == 1.0


def test_lexical_vector_shape_matches_names():
    vec = lexical_features("テスト").to_vector()
    assert vec.shape[0] == len(LexicalFeatures.feature_names())


def test_prosody_vector_is_finite_and_sized():
    feats = ProsodyFeatures(f0_mean=200, f0_range_st=5.0, leading_silence_s=0.8)
    vec = feats.to_vector()
    assert vec.shape[0] == len(ProsodyFeatures.feature_names())
    assert np.all(np.isfinite(vec))


def test_prosody_summary_flags_flat_and_pause():
    feats = ProsodyFeatures(f0_range_st=1.2, leading_silence_s=0.9, intensity_mean_db=52)
    # Japanese summary (fed to the LLM) should mention flat pitch and the pause.
    ja = feats.summary()
    assert "平坦" in ja and "返答まで" in ja
    # English variant kept for logs/debugging.
    en = feats.summary_en()
    assert "flat" in en and "pause before answering" in en


def test_extract_prosody_on_synthetic_tone():
    librosa = pytest.importorskip("librosa")  # noqa: F841
    from oneinbox_handoff.prosody import extract_prosody, TARGET_SR

    # 0.5s silence, then a 1s 200Hz tone -> expect ~0.5s leading silence.
    sr = TARGET_SR
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    t = np.linspace(0, 1.0, sr, endpoint=False)
    tone = 0.3 * np.sin(2 * np.pi * 200 * t).astype(np.float32)
    y = np.concatenate([silence, tone])
    feats = extract_prosody(y, sr=sr, n_words=3)
    assert feats.duration_s == pytest.approx(1.5, abs=0.05)
    assert feats.leading_silence_s > 0.3  # detected the leading silence
