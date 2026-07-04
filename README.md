# Honne (本音)

**Hearing the feeling behind the words — an emotion-confidence handoff layer for Japanese voice agents.**

*Honne* is a person's true feelings; *tatemae* is the polite face they show. In a
support or sales call, `大丈夫です` ("it's fine") is tatemae. Whether the customer
is genuinely fine or quietly about to churn lives in the *honne* — the pitch,
the pause, the flatness of the voice. The moment speech-to-text turns audio into
text, that signal is gone, and the transcript reads the same either way.

Honne puts it back. It reconstructs the prosodic signal STT throws away, fuses it
with the transcript into a confidence-scored read of the customer's intent, and
uses a simple gate to decide whether the AI should answer, ask one clarifying
question, or hand off to a human — and it logs every time it wasn't sure, so the
"silent" failures finally become measurable.

> The import package is named `oneinbox_handoff` (this was built for OneInbox's
> voice CX stack). "Honne" is the project name.

---

## The problem, in one exchange

```
Agent:    申し訳ございません。少しお時間をいただいております。
          (Sorry, this is taking a moment.)
Customer: 大丈夫です。
```

That reply can mean any of these:

| What it sounds like | What it means | Right action |
|---|---|---|
| bright, prompt | "I'm fine, take your time" | proceed |
| warm, soft | "don't worry about it" | proceed |
| flat, clipped, long pause first | "it's *fine*." (annoyed) | **escalate** |
| toneless, disengaged | "whatever, forget it" | **escalate** — about to churn |

**The transcript is identical in all four.** You can't prompt your way out of
this with conversation history, because the ambiguity isn't in the words — it's
acoustic. That's what makes it a genuine voice-agent problem and not a chatbot
problem wearing a voice costume.

Why it matters commercially: if the AI reads a flat, frustrated `大丈夫です` at
face value and closes the ticket, the handoff that was supposed to happen didn't.
It doesn't show up as an error. The ticket looks resolved. The customer just
doesn't come back. **It's churn with no flag on it.**

---

## Results

Numbers below are from a real run on a Kaggle T4, training/evaluating on the
[JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus)
Japanese emotional-speech corpus (native-labelled, 6 emotions). Reproduce them
with `notebooks/oneinbox_handoff_kaggle.ipynb`.

**Emotion classifier (held-out JVNV, 260 utterances)**
- Accuracy **0.785**, macro-F1 **0.793**
- Escalation recall on negative-emotion utterances **0.99**

**The metric OneInbox can't currently measure — "silent frustration rate":**

| Policy | Negative utterances caught | Recall |
|---|---|---|
| Naive (transcript only) | 82 / 163 | 0.50 |
| Honne (confidence-gated) | 162 / 163 | **0.99** |

The gated layer recovers **80 churn-risk turns per 260** that a transcript-only
pipeline would have silently resolved.

**The `大丈夫です` before/after** — same transcript, prosody decides the action:

| transcript | prosody | naive | Honne |
|---|---|---|---|
| 大丈夫です | flat, 0.9 s pause | proceed | **escalate** |
| 大丈夫です | bright, immediate | proceed | proceed |
| 考えておきます | hesitant, falling | proceed | **escalate** |
| はい | short backchannel | proceed | **clarify** |

**Motivating statistic (WRIME, 8,000 posts):** readers perceive a *different*
dominant emotion than the writer intended in **46.5%** of cases — the text-domain
shadow of the same ambiguity.

---

## How it works

```
Audio (.wav)
   │
   ├─► ASR (faster-whisper / ReazonSpeech) ──► transcript + word timestamps
   │
   ├─► Prosody (Parselmouth + librosa) ──► pitch contour, pauses, energy,
   │                                        speaking rate, jitter/shimmer/HNR
   │            │
   │            ▼
   │   Fusion classifier  (prosody ⊕ lexical cues ⊕ text embedding)
   │            │            → { emotion, confidence, full distribution }
   │            ▼
   │   Confidence gate
   │     ├─ confident              → proceed  (agent answers/closes)
   │     ├─ unsure                 → clarify  (agent asks ONE question)
   │     └─ unsure + negative lean → escalate (tag "silent-frustration risk")
   │            │
   │            ▼
   │   Response LLM (Qwen3) — writes the reply, told HOW the customer sounded
   │
   └─► Analytics: every turn logged, including what the AI wasn't sure about
```

The design choice that matters: most systems only measure what the AI got right.
Honne also measures what it *wasn't sure about*, and that visibility is the
product. Confidence becomes a first-class signal, not something buried inside the
model.

---

## Quickstart (Kaggle)

1. Zip the `oneinbox_handoff/` folder + `requirements.txt` and upload it as a
   Kaggle dataset. Add the [JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus)
   corpus as a second dataset input.
2. Settings → **Accelerator: GPU T4 ×2**, **Internet: On** (first run pulls the
   embedding model + Qwen3 from Hugging Face; WRIME is fetched from the source
   repo).
3. Open `notebooks/oneinbox_handoff_kaggle.ipynb` and **Run All**. If JVNV isn't
   attached the notebook falls back to a synthetic corpus so every stage still
   runs end to end.

Running locally instead:

```bash
pip install -e ".[dev]"     # or: pip install -r requirements.txt
pytest -q                   # gate/feature/fusion tests, no GPU or model download needed
```

---

## Repo layout

```
oneinbox_handoff/
  config.py          one dataclass threaded through every stage
  asr.py             speech→text with word timestamps (faster-whisper / ReazonSpeech)
  prosody.py         pitch / pause / energy / voice-quality extraction
  text_features.py   multilingual sentence embedding + interpretable lexical cues
  fusion.py          calibrated late-fusion classifier → confidence-scored emotion
  gate.py            the proceed / clarify / escalate policy
  llm.py             Qwen3 response generation + a judge for cross-checking
  pipeline.py        end-to-end orchestrator; emits an Analytics-ready trace
  evaluation.py      benchmark, silent-frustration-rate, judge comparison
  data/              JVNV + WRIME loaders, canonical emotion mapping
  demo_data.py       the 大丈夫です demo set + the ambiguous-phrase training snippets
notebooks/
  oneinbox_handoff_kaggle.ipynb
docs/
  PROJECT_BRIEF.md   the one-page write-up (start here if you're evaluating this)
tests/
```

---

## Validating without native fluency

We don't personally judge Japanese emotional nuance, and we don't pretend to.
Instead:

1. **Benchmark against native-labelled audio** (JVNV) — the accuracy/recall
   numbers above come from labels native annotators already produced.
2. **Cross-check with the LLM** — run each utterance through the model twice, once
   text-only and once told how it was said, and watch where the two disagree.
3. **Flag the demo snippets for a native check** — the ~6 ambiguous-phrase
   examples we author are the one thing that still wants a 30-minute review by a
   native speaker (or OneInbox's Tokyo team) before shipping. That's stated
   plainly rather than hidden.

---

## A note on scope (read this before quoting a number)

- The `neutral` class scores a perfect F1 only because JVNV has no neutral
  category — that label comes solely from our small augmentation set and is
  trivially separable. Don't over-read it.
- The ambiguous-phrase training snippets carry labels we assigned from described
  acoustics, not native-verified ground truth. They're the proposal's "20–30
  labelled snippets" MVP, and they're the piece a native reviewer should confirm.
- Everything else — the JVNV benchmark, the gated-vs-naive gap, the WRIME
  statistic — rests on data other people labelled.

---

## Licensing

MIT (this code). The models and corpora it uses are permissively licensed —
faster-whisper/ReazonSpeech (Apache), Qwen3 (Apache-2.0), Parselmouth (MIT),
librosa (ISC), sentence-transformers (Apache). Note that ReazonSpeech's *training
corpus* is usage-restricted even though its released weights are Apache; the
distinction is worth keeping straight for a commercial deployment.
