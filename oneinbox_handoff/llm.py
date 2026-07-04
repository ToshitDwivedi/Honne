"""LLM stage: turn a gated decision into an actual utterance, and serve as an
independent judge for validation.

Two responsibilities, deliberately in one place because they share a model:

1. :meth:`HandoffLLM.respond` — given ``{transcript, prosody summary, gate
   decision}``, produce the concrete thing the voice agent should *say*: a normal
   reply (proceed), a single clarifying question (clarify), or a short internal
   handoff summary for the human agent (escalate). Crucially the LLM is told
   *how* the customer sounded, not just what they said — that's the prosody
   summary flowing through.

2. :meth:`HandoffLLM.judge_sentiment` — a text-only sentiment/intent judgement
   used by the validation ensemble. Running the same utterance through several
   independent models and measuring *agreement* gives a second, model-based read
   on ambiguity (see :mod:`evaluation`).

Loading is defensive: the configured model id is tried first, then the
fallbacks, so the notebook keeps working even if one exact checkpoint is
unavailable in a given environment.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence

from .config import Config
from .gate import Action, GateDecision
from .logging_utils import get_logger

logger = get_logger("llm")


SYSTEM_PROMPT = (
    "あなたは日本語カスタマーサポートの音声AIエージェントの補助システムです。"
    "お客様の発話内容（文字起こし）と『どのように話されたか』という音声的特徴"
    "（プロソディ）の両方を考慮して、簡潔で自然な日本語で応答します。"
    "推測が不確実な場合は、無理に断定せず、一つだけ確認の質問をします。"
    "You assist a Japanese voice support agent. Always reply in natural Japanese "
    "unless asked otherwise."
)

# Instruction templates per gate action. Kept short; the model is capable.
_ACTION_INSTRUCTIONS = {
    Action.PROCEED: (
        "お客様は落ち着いており、通常どおり対応して問題ありません。"
        "丁寧に要件を進める短い返答を1つ生成してください。"
    ),
    Action.CLARIFY: (
        "お客様の真意が不確実です。相手を急かさず、状況を確認するための"
        "自然な質問を『1つだけ』生成してください。例：『先ほどのご案内で"
        "問題なく解決できておりますでしょうか？』"
    ),
    Action.ESCALATE: (
        "お客様は不満を抱えている可能性が高く、人間の担当者へ引き継ぐべき状況です。"
        "お客様への短い一言（担当者にお繋ぎする旨）と、人間の担当者向けの引き継ぎ"
        "メモ（何が起きているか・注意点）を生成してください。"
    ),
}


class HandoffLLM:
    """Chat LLM wrapper for response generation and ensemble judging."""

    def __init__(self, config: Config):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.model_id: Optional[str] = None

    # -- loading --------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        candidates = [self.config.llm_model, *self.config.llm_fallbacks]
        quant_kwargs = {}
        if self.config.llm_load_in_4bit and self.config.device == "cuda":
            try:
                from transformers import BitsAndBytesConfig

                quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
            except Exception as exc:
                logger.warning("4-bit quantisation unavailable (%s); loading full precision", exc)

        last_err: Optional[Exception] = None
        for cand in candidates:
            try:
                logger.info("loading LLM '%s'", cand)
                self.tokenizer = AutoTokenizer.from_pretrained(
                    cand, cache_dir=self._cache, trust_remote_code=True
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    cand,
                    cache_dir=self._cache,
                    trust_remote_code=True,
                    torch_dtype=torch.float16 if self.config.device == "cuda" else torch.float32,
                    device_map="auto" if self.config.device == "cuda" else None,
                    **quant_kwargs,
                )
                self.model_id = cand
                logger.info("LLM ready: %s", cand)
                return
            except Exception as exc:  # pragma: no cover - environment dependent
                logger.warning("could not load '%s': %s", cand, exc)
                last_err = exc
        raise RuntimeError(f"no LLM could be loaded from {candidates}: {last_err}")

    @property
    def _cache(self) -> Optional[str]:
        return str(self.config.model_cache) if self.config.model_cache else None

    # -- generation core ------------------------------------------------
    def _chat(self, messages: List[Dict[str, str]], max_new_tokens: Optional[int] = None,
              temperature: Optional[float] = None) -> str:
        self._ensure_loaded()
        import torch

        # Disable Qwen3 "thinking" mode: we want the reply itself, not an English
        # chain-of-thought that eats the token budget and (for escalate cases)
        # truncates before any Japanese is produced. Older tokenizers (Qwen2.5,
        # the fallback) don't accept the kwarg, so degrade gracefully.
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        temp = self.config.llm_temperature if temperature is None else temperature
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens or self.config.llm_max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        # Only pass sampling params when actually sampling — otherwise transformers
        # warns that temperature/top_p are ignored under greedy decoding.
        if temp and temp > 0:
            gen_kwargs.update(do_sample=True, temperature=temp, top_p=0.9)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        gen = out[0][inputs["input_ids"].shape[1]:]
        decoded = self.tokenizer.decode(gen, skip_special_tokens=True).strip()
        return _strip_think(decoded)

    # -- public: response generation -----------------------------------
    def respond(
        self,
        transcript: str,
        prosody_summary: str,
        decision: GateDecision,
        history: Optional[Sequence[Dict[str, str]]] = None,
    ) -> str:
        """Generate the agent's actual utterance for a gate decision."""
        instruction = _ACTION_INSTRUCTIONS[decision.action]
        context = (
            f"【お客様の発話】{transcript}\n"
            f"【音声的特徴】{prosody_summary}\n"
            f"【推定感情/意図】{decision.sentiment}（確信度 {decision.confidence:.2f}）\n"
            f"【判定】{decision.action.value} — {decision.reason}\n\n"
            f"{instruction}"
        )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": context})
        return self._chat(messages)

    # -- public: ensemble judge ----------------------------------------
    def judge_sentiment(
        self, transcript: str, labels: Sequence[str],
        history: Optional[Sequence[Dict[str, str]]] = None,
        prosody_summary: Optional[str] = None,
    ) -> Dict[str, object]:
        """Sentiment/intent judgement, returned as structured JSON.

        Used for the validation ensemble. Returns
        ``{"label": str, "confidence": float, "rationale": str}``.

        When ``prosody_summary`` is given, the judge is told *how* the utterance
        was said (a prosody-aware judge); when it is ``None`` the judge sees the
        transcript only. Running both and comparing them shows how much of the
        signal lives in acoustics rather than text — the project's whole thesis.
        """
        label_list = ", ".join(labels)
        if prosody_summary:
            source = (
                "文字起こしに加えて、実際にどのように話されたかを表す音声的特徴"
                "（プロソディ）が与えられます。丁寧な言葉は本心を隠すことがあります。"
                "言葉そのものよりも音声的特徴を重視し、話者の『本当の』感情状態を"
                "推定してください。音声的特徴に手がかりがある場合、安易に neutral を"
                "選ばないでください。"
            )
            context = (
                f"【発話】{transcript}\n【音声的特徴】{prosody_summary}\n\n"
            )
        else:
            source = (
                "文字起こしのみが与えられ、音声情報は含まれません。"
                "テキストだけから判断してください。"
            )
            context = f"【発話】{transcript}\n\n"
        instruction = (
            "次のお客様の発話の感情/意図を、以下のラベルから1つ選んでください。"
            f"ラベル: [{label_list}]。" + source +
            "確信度(0.0-1.0)も付けてください。"
            'JSONのみを出力: {"label": "...", "confidence": 0.0, "rationale": "..."}'
        )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": context + instruction})
        raw = self._chat(messages, max_new_tokens=160, temperature=0.0)
        return _parse_judge_json(raw, labels)


def _strip_think(text: str) -> str:
    """Remove any Qwen3 ``<think>...</think>`` reasoning left in the output.

    A safety net for cases where ``enable_thinking=False`` wasn't honoured (or the
    block was truncated). If a closing tag is present we keep only what follows
    it; then we drop any complete blocks.
    """
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()


def _parse_judge_json(raw: str, labels: Sequence[str]) -> Dict[str, object]:
    """Best-effort extraction of the judge's JSON verdict."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            label = str(obj.get("label", "")).strip()
            # Snap to the nearest known label if the model paraphrased.
            if label not in labels:
                label = next((l for l in labels if l in label or label in l), labels[0])
            conf = float(obj.get("confidence", 0.5))
            return {"label": label, "confidence": max(0.0, min(1.0, conf)),
                    "rationale": str(obj.get("rationale", "")), "raw": raw}
        except Exception:
            pass
    # Fallback: substring match against labels.
    label = next((l for l in labels if l in raw), labels[0])
    return {"label": label, "confidence": 0.34, "rationale": "unparsed", "raw": raw}
