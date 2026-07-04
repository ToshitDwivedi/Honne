# Honne — Project Brief

*An emotion-confidence handoff layer for Japanese voice agents.*

This is a short write-up of a prototype we built around a specific failure mode
in Japanese voice CX: the moment a customer says one thing and means another, and
the only evidence is in how they said it. It's aimed at OneInbox's hybrid AI +
human model, where the whole value depends on the AI knowing when it's out of its
depth and handing off.

---

## The problem

Take a routine support exchange:

> **Agent:** 申し訳ございません。少しお時間をいただいております。 *(Sorry, this is taking a moment.)*
> **Customer:** 大丈夫です。

Those two words can mean "I'm fine, take your time," or they can mean a clipped,
flat "it's *fine*" from someone who's already decided to leave. The transcript is
identical. The difference is entirely acoustic — pitch, pause length, energy,
flatness of tone — and it's gone the instant STT runs.

This is worth being precise about, because a lot of "AI can't understand
Japanese nuance" examples are really text problems in disguise; they can be
mostly solved with conversation history and a good prompt. This one can't. There
is no amount of reasoning over the transcript that recovers information the
transcript never contained. That's what makes it a real voice-agent problem
rather than a chatbot problem, and it's why we led with it.

## Why it matters to OneInbox specifically

OneInbox's positioning is that AI and humans run CX together — the AI handles
volume, humans step in for the complex, emotional conversations. That handoff is
only as good as the AI's ability to notice it should happen. If a frustrated
customer's flat `大丈夫です` gets read at face value, the AI closes the ticket
instead of escalating — which is exactly the case the hybrid model exists to
catch.

And the failure is invisible. Nothing in the transcript flags it. The ticket
shows as resolved in Analytics. The customer simply doesn't come back. It's churn
with no error attached to it — which means today it can't even be counted.

## What we built

A five-stage pipeline plus one decision gate:

1. **ASR** transcribes the audio and keeps word-level timestamps.
2. **Prosody extraction** (Praat + librosa) pulls back the discarded signal:
   pitch contour, pause structure, energy, speaking rate, and voice-quality
   measures like jitter and shimmer.
3. **A fusion classifier** combines "what was said" (a multilingual sentence
   embedding) with "how it was said" (the prosody) into a single, calibrated,
   confidence-scored read of the customer's emotion.
4. **A confidence gate** turns that into an action — proceed, ask one clarifying
   question, or escalate to a human — and tags low-confidence negative reads as
   "silent-frustration risk."
5. **A response LLM** (Qwen3, run locally) writes the actual Japanese reply, and
   it's told how the customer sounded, not just what they said.

Every turn is logged with its confidence, so the things the AI wasn't sure about
become a measurable stream instead of disappearing.

Everything is open and self-hostable — no per-minute STT fees, no proprietary
dependencies, nothing that needs access to OneInbox infrastructure to prove out.
It runs on a single GPU.

## What the numbers say

Trained and evaluated on JVNV, a native-labelled Japanese emotional-speech corpus
(so the ground truth isn't ours to get wrong):

- The fusion classifier reaches **78.5% accuracy** on a held-out 6-emotion set,
  and routes **99%** of negative-emotion utterances away from silent auto-resolution.
- Against a transcript-only baseline on the same inputs: the naive policy catches
  **50%** of churn-risk turns; the gated layer catches **99%** — recovering **80**
  silently-missed turns per 260.
- We propose a metric OneInbox doesn't currently have: a **silent frustration
  rate** — the share of AI-resolved turns that carried a low-confidence negative
  signal nobody acted on. On this set it's **45%**. It's a number the current
  pipeline literally cannot compute, because it discards the input needed for it.

For context on the underlying ambiguity: in WRIME (a corpus where each post is
labelled by both its writer and independent readers), readers perceive a
different dominant emotion than the writer intended in **46.5%** of 8,000 posts.
The gap between meant and perceived is real and large.

## How we validated it without speaking Japanese

We were careful not to fake fluency we don't have:

- **Ground truth comes from native annotators** — the accuracy and recall numbers
  are measured against JVNV's existing labels, not our judgment.
- **We cross-check with the LLM** — running each utterance text-only versus
  prosody-aware and watching where the two verdicts split. (Interestingly, the
  LLM often can't recover the hard cases from a described prosody, which is
  precisely why the measured-feature pipeline is the real contribution and a
  bigger prompt isn't.)
- **We flag exactly what still needs a native check** — the handful of
  ambiguous-phrase demo snippets we authored. The honest ask is 30 minutes with
  someone on your Tokyo team to confirm they read naturally before anything
  ships. Knowing where our certainty ends is, fittingly, the same instinct the
  product is built on.

## What we'd need to make it real

The prototype uses JVNV audio and hand-authored snippets. To productionize:

- **Access to real call audio** (or the STT vendor's word-level timestamps and
  any pitch/confidence metadata it already exposes — many ASR APIs do).
- **A small, native-labelled set of the ambiguous closing/refusal phrases** as
  they actually occur in OneInbox calls. That's the highest-leverage data to
  collect, and it's cheap.
- A short calibration pass on the gate thresholds against your CSAT / reopen data.

## The honest scope

The synthetic fallback in the notebook proves the mechanism; the JVNV path proves
the numbers. The one thing still owed is native review of the demo snippets. We'd
rather say that plainly than present a number we can't stand behind — which is the
whole point of a confidence gate in the first place.
