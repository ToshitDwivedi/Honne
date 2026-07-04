"""End-to-end orchestrator: audio -> ASR -> prosody -> fusion -> gate -> LLM.

This is the object the notebook (and, in a real deployment, the call-handling
service) drives. It threads a single :class:`~oneinbox_handoff.config.Config`
through every stage and returns a :class:`PipelineTrace` capturing *all*
intermediate outputs — because the product isn't just the final reply, it's the
**visibility** into what the AI wasn't sure about. Every trace is a ready-to-log
Analytics record.

Two entry points:

- :meth:`HandoffPipeline.process` — full path from an audio file.
- :meth:`HandoffPipeline.process_features` — start from a transcript + a
  :class:`ProsodyFeatures` (used by the no-audio demo snippets and for unit
  tests), skipping ASR.

Plus :meth:`naive_trace`, the transcript-only baseline used for the before/after
comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .asr import ASRResult, Transcriber
from .config import Config
from .fusion import FusionClassifier, IntentPrediction, assemble_features
from .gate import GateDecision, decide, naive_decision
from .llm import HandoffLLM
from .logging_utils import get_logger, log_time
from .prosody import ProsodyFeatures, extract_prosody
from .text_features import TextEncoder

logger = get_logger("pipeline")


@dataclass
class PipelineTrace:
    """Everything one utterance produced — the Analytics record."""

    transcript: str
    prosody: ProsodyFeatures
    prosody_summary: str
    prediction: IntentPrediction
    decision: GateDecision
    reply: Optional[str] = None
    asr_confidence: float = 1.0
    audio_path: Optional[str] = None
    meta: Dict[str, object] = field(default_factory=dict)

    def to_log_record(self) -> dict:
        """Flat dict suitable for a CSV/DB row in the Analytics pillar."""
        rec = {
            "audio_path": self.audio_path,
            "transcript": self.transcript,
            "asr_confidence": round(self.asr_confidence, 4),
            "prosody_summary": self.prosody_summary,
            "sentiment": self.prediction.label,
            "confidence": round(self.prediction.confidence, 4),
            "entropy": round(self.prediction.entropy, 4),
            "action": self.decision.action.value,
            "reason": self.decision.reason,
            "negative_mass": round(self.decision.negative_mass, 4),
            "is_silent_risk": self.decision.is_silent_risk,
            "reply": self.reply,
        }
        # a few of the most pitch-relevant raw prosody numbers, for auditing
        for k in ("f0_range_st", "leading_silence_s", "longest_pause_s", "intensity_mean_db"):
            rec[f"prosody_{k}"] = round(getattr(self.prosody, k), 3)
        return rec


class HandoffPipeline:
    """Composes the stages; lazily loads heavy components on first use."""

    def __init__(
        self,
        config: Config,
        fusion: FusionClassifier,
        encoder: Optional[TextEncoder] = None,
        transcriber: Optional[Transcriber] = None,
        llm: Optional[HandoffLLM] = None,
        generate_replies: bool = True,
    ):
        self.config = config
        self.fusion = fusion
        self.encoder = encoder or TextEncoder(
            config.text_embedding_model, device=config.device,
            cache_dir=str(config.model_cache) if config.model_cache else None,
        )
        self.transcriber = transcriber  # None until an audio path is processed
        self._llm = llm
        self.generate_replies = generate_replies

    # -- lazy heavy deps ------------------------------------------------
    @property
    def llm(self) -> HandoffLLM:
        if self._llm is None:
            self._llm = HandoffLLM(self.config)
        return self._llm

    def _ensure_transcriber(self) -> Transcriber:
        if self.transcriber is None:
            self.transcriber = Transcriber(self.config)
        return self.transcriber

    # -- core -----------------------------------------------------------
    def _classify(self, transcript: str, prosody: ProsodyFeatures) -> IntentPrediction:
        x = assemble_features(prosody, transcript, self.encoder)
        return self.fusion.predict_one(x)

    def process_features(
        self,
        transcript: str,
        prosody: ProsodyFeatures,
        history: Optional[List[Dict[str, str]]] = None,
        asr_confidence: float = 1.0,
        audio_path: Optional[str] = None,
        generate: Optional[bool] = None,
    ) -> PipelineTrace:
        """Run fusion -> gate -> (optional) LLM from features already in hand."""
        pred = self._classify(transcript, prosody)
        decision = decide(pred, self.config)
        summary = prosody.summary()
        reply = None
        if (self.generate_replies if generate is None else generate):
            reply = self.llm.respond(transcript, summary, decision, history=history)
        return PipelineTrace(
            transcript=transcript,
            prosody=prosody,
            prosody_summary=summary,
            prediction=pred,
            decision=decision,
            reply=reply,
            asr_confidence=asr_confidence,
            audio_path=audio_path,
        )

    def process(
        self,
        audio_path: str | Path,
        history: Optional[List[Dict[str, str]]] = None,
        generate: Optional[bool] = None,
    ) -> PipelineTrace:
        """Full path: transcribe, extract prosody, classify, gate, respond."""
        audio_path = str(audio_path)
        with log_time(logger, f"ASR {Path(audio_path).name}"):
            asr: ASRResult = self._ensure_transcriber().transcribe(audio_path)
        prosody = extract_prosody(audio_path, n_words=asr.n_words)
        return self.process_features(
            transcript=asr.text,
            prosody=prosody,
            history=history,
            asr_confidence=asr.asr_confidence,
            audio_path=audio_path,
            generate=generate,
        )

    # -- baseline for before/after -------------------------------------
    def naive_trace(
        self,
        transcript: str,
        prosody: ProsodyFeatures,
        history: Optional[List[Dict[str, str]]] = None,
        generate: bool = False,
    ) -> PipelineTrace:
        """Transcript-only baseline: classify *without* prosody, then apply the
        naive 'proceed unless explicitly negative' rule.

        We zero out the prosody vector so the classifier sees only text — this is
        the apples-to-apples 'what a text pipeline would have decided' path.
        """
        blank = ProsodyFeatures()  # all-zero -> no acoustic information
        x = assemble_features(blank, transcript, self.encoder)
        pred = self.fusion.predict_one(x)
        decision = naive_decision(pred, self.config)
        reply = None
        if generate:
            reply = self.llm.respond(transcript, "（音声情報なし）", decision, history=history)
        return PipelineTrace(
            transcript=transcript,
            prosody=blank,
            prosody_summary="(transcript-only baseline: prosody discarded)",
            prediction=pred,
            decision=decision,
            reply=reply,
            meta={"pipeline": "naive"},
        )
