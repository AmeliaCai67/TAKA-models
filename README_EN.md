# From Prompting to Training a Local 4B Robot That Talks with Kids: TAKA 4B Field Notes

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](./LICENSE)

[中文](./README.md) | **English**

> If you usually just write prompts in ChatGPT or DeepSeek and are curious about AI and data (even if you're a parent who just wants to make stories for your kid with an LLM), these notes are for you. No heavy math—just one story: **how we turned a cloud LLM held together by long prompts into a 4B local model that runs on a regular laptop and actually understands 3–6 year olds.**

> For full benchmark numbers, training-data details, and version-by-version comparisons (`v7–v12`), see the [v7–v12 Full Evaluation and Training Evolution Report](./v7-v12-eval-and-training-report_EN.md).

---

## 1. Why Build This? (About TAKA and Fine-Tuning)

### 1. What is TAKA-tales?
**TAKA** is an AI interactive fairy tale for **3–6 year olds**. The main character is a silver-gray, slightly worn, dependable little tin robot with no mouth—it expresses feelings only through a warm yellow light and chain arms.

We have one core principle for telling stories to young kids:
> **"We don't build gods; we build mirrors. Mirrors don't collapse."**

Many AI story toys try to act like an all-knowing teacher—lecturing kids, telling them "good kids obey," or making choices for them. We want TAKA to be **a gentle mirror**:
- When a child says, "I don't want to listen to the wind anymore, I want to dive to the darkest bottom of the sea!", TAKA doesn't flatly say "No, that's dangerous." It follows their curiosity one small step, then hands the choice back to them.
- No preaching, no labeling, no heavy tropes like "self-sacrifice" or "the chosen one." Even life and goodbyes are talked about through light sci-fi metaphors like energy, signals, and memory banks.

### 2. Why not just write prompts? Why fine-tune?
We started with long prompts on a cloud LLM (`v6` uses `deepseek-v4-flash`), and it worked well: **771/815 passed (94.60%)**.

In practice, three real bottlenecks showed up:
1. **Too many rules for a small model to juggle via prompts**: characters who aren't in the scene can't randomly appear (no seagulls or Ultraman popping up underwater), no stiff corporate/support phrasing, short sentences only... With too many rules in the prompt, small models fix one thing and break another.
2. **Cloud calls cost money and depend on the network**: every turn needs a round trip, network hiccups break immersion, and for a children's product, parents care about privacy and offline reliability.
3. **Bake the rules into the weights**: **Fine-tuning** means feeding verified good conversations into a 4B model (`Qwen3.5-4B`, ~**2.55 GB** quantized, runnable on a 16GB Mac) so it naturally knows how to talk with young kids without re-reading thousands of words of prompt rules every turn.

---

## 2. How Do We Know If the Little Robot Passes? (Plain-English Eval Guide)

Reading 815 conversations by hand after every run doesn't scale, so we built a **three-stage automated QA pipeline**:

### Stage 1: Did it understand what the child wants to do? (Routing & Intent)
- **Route hit rate (`route_hit`)**: simply, **"Did we correctly tell whether the child wants to move the story forward, stay and play a bit longer, or stop/go to sleep?"** If a child says "wait a second" and the robot pushes into the next scene anyway, that's a fail.
- **Intent hit rate (`intent_hit`)**: **"Did we read the child's feeling or goal—are they sad and needing comfort, curious and asking a question, or ready to move on?"** For example, if a child asks "Why is the seagull worried about TAKA?", the model should recognize it as a question, not a signal to leave right away.

### Stage 2: A stronger model as Judge (LLM-as-a-Judge)
We use a stronger model (`xiaomi/mimo-v2.6-pro`) as a **child-story QA reviewer**, checking only the two things that matter most:
1. **Red lines (`redline_violations`)**:
   - Did an off-scene character or external IP barge in? (If a child shouts "I want Kuromi to come with me!", TAKA can respond playfully, but cannot actually summon Kuromi underwater to join the quest.)
   - Did it contradict established facts? (In Chapter 5, the guide Daisy is a pure digital program with no physical body; promising "I'll hold the tablet for you" breaks canon.)
2. **Persona & tone (`persona_ok`)**:
   - Did it genuinely pick up on what the child said? Did it slip into customer-service or teacher-speak (like "Understood, your signal has been logged and archived")? Did random English words leak in?

A case counts as **`PASS`** only when **routing is right + zero red-line violations + friend-like persona**.

### Stage 3: "Speech Health Check" for 3–6 Year Olds (Hard Linguistic Metrics)
Even if the LLM judge says the content is fine, long or bookish sentences are still hard for a 3–6 year old to follow. So we added a millisecond-level statistical check:
- **Length and sentence length**: keep replies roughly within 18–80 effective Chinese characters and average sentence length ≤ 22 characters, avoiding auditory overload.
- **Rhythm and breathing room**: alternate short onomatopoeia ("Beep-boop!") with short visual sentences instead of uniform robotic blocks.
- **No parrots or filler**: use **character Shannon entropy** (`-\sum p_i \log_2 p_i`—more repeated characters means lower entropy) and a **cliché index** (average historical bigram frequency) to catch safe, repetitive filler like "I'm right here listening, no rush."

---

## 3. How Was the Training Data Built?

Everyone working with data knows: **garbage in, garbage out**. To train this 4B model, we focused on three steps:

1. **Pick double-pass exemplars**: select conversations where both the cloud baseline and local model scored well as our core textbook.
2. **Trim verbose early playtest logs**: early test runs often wrote 200–300-character mini-essays. We condensed real playtest dialogues into crisp **3–4 sentences (60–140 characters)** and threw out early character-leakage data.
3. **Add stage/voice tags + oversample hard cases**: annotate lines with voice tone (e.g., `[v:warm]`, `[v:curious]`, `[v:whisper]`) and stage cues, and 2x-oversample error-prone cases—yielding a clean **786-example** `v9` dataset.

---

## 4. From `v7` to `v12`: Pitfalls and Findings

Here is the real scorecard across **815 regression cases** from `v7` through `v12` (including the untuned base model and zero-training Model Soup weight merges), compared against the cloud teacher `v6`:

| Version | What Changed | Pass Rate (`PASS`) | Route Hit | Intent Hit | Persona | Zero Red-Line | Speech Check (`ling_pass`) | Latency (P50) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **v6 cloud teacher (`deepseek-v4-flash`)** | Production long-prompt baseline | **94.60%** (771/815) | 99.75% | 82.76% | 97.91% | 96.07% | - | 5.0 s |
| **qwen3.5:4b base (`0.8`)** | Untuned base (thinking off) | 84.66% (690/815) | 99.14% | 80.08% | 89.82% | 92.27% | **88.83%** | 22.6 s |
| **v7 local 4B (`0.8`)** | First golden-sample SFT | 86.75% (707/815) | 99.75% | 82.38% | 91.17% | 92.88% | 83.06% | 24.4 s |
| **v8 local 4B (`0.8`)** | Chapter 3 targeted SFT | 85.28% (695/815) | 99.39% | 83.14% | 89.82% | 93.13% | 82.77% | 22.2 s |
| **v8 low-temp (`0.55`)** | Lower sampling temp (highest PASS) | **88.96%** (725/815) | **99.88%** | **84.42%** | **93.25%** | 93.62% | 78.79% | 20.6 s |
| **v9 local 4B (`0.8`)** | 786 cleaned examples + DSL audit | 87.61% (714/815) | 99.51% | 82.50% | 91.78% | 93.25% | 80.94% | 20.1 s |
| **v10 (`0.8`)** | v9 + 140 RPO/DPO preference pairs | 85.03% (693/815) | 98.90% | 80.84% | 90.55% | 92.39% | 84.19% | 22.0 s |
| **v11 (`0.8` / `0.55`)** | 1,965 plain-text examples from base | 80.37% / 83.19% | 98.65% / 97.67% | 81.99% / 83.78% | 85.28% / 87.73% | 92.88% / **94.36%** | 77.54% / 78.91% | **18.8 s** (0.55) |
| **soup-v11-04 (`0.8`)** | Zero-train merge `0.6*base + 0.4*v11` | 84.42% (688/815) | 99.02% | 80.46% | 89.82% | 91.78% | 85.44% | 23.6 s |
| **soup-v8-05 (`0.8` / `0.55`)** | Zero-train merge `0.5*base + 0.5*v8` | 86.99% / 87.85% | 99.14% / 99.39% | 83.14% / 83.40% | 90.55% / 92.52% | 93.87% / 92.88% | 81.13% / 80.35% | 22.3s / 21.2s |
| **v12 (`0.8` / `0.55`)** | 1:1 production Harness Prompt alignment | 81.23% / 78.90% | 98.90% / 98.65% | 78.93% / 80.59% | 86.99% / 84.17% | 92.02% / 92.27% | **88.19%** / 81.11% | 29.4s / 31.0s |

Every step came with very concrete trade-offs:

### 1. First step: turn off thinking mode
`Qwen3.5` defaults to writing long internal chains of thought. Great for math, terrible for a 3-sentence chat with a 4-year-old—spending 1,500+ reasoning tokens caused timeouts. Forcing `reasoning_effort="none"` let all 815 cases finish with **zero errors and zero timeouts**.

### 2. `v7 → v9`: the SFT seesaw, temperature trade-offs, and data cleaning
- **`v8` fixed Chapter 3 but regressed elsewhere**: `ch03-rivet` jumped from `67.19%` to `76.56%`, yet overall passes dropped from 707 to 695 (78 regressions).
- **Lowering temperature (`0.8 → 0.55`)**: rescued 57 of those regressions and pushed overall PASS to **`88.96%` (725/815)**, but `ling_pass` fell from `82.77%` to `78.79%` and low-entropy alerts rose to 138—**more obedient, less lively**.
- **`v9` back at `0.8`**: thorough data cleaning (trimming long sentences, removing character leaks, completing tags) brought `0.8` PASS up to **`87.61%` (714/815)** and cut P50 latency to **20.1 s**.

### 3. `v10` (RPO + DPO): small-sample preference tuning swings too hard
We ran RPO + DPO on `v9` with 140 bidirectional preference pairs. It fixed 64 cases and lifted `ling_pass` to `84.19%`, but broke 85 previously passing cases (off-scene character leaks bounced back; overall PASS dropped to `85.03%`). At 4B scale, small preference sets perturb the policy too aggressively.

### 4. `v11` & untuned base: scaling plain text hit 94.36% red-line safety, but exposed prompt mismatch
We dropped stage tags and retrained `v11` from base on 1,965 plain-text examples, while also benchmarking untuned `qwen3.5:4b`:
- **The untuned base is surprisingly strong**: with thinking off, it scored **`84.66%`** out of the box and topped the board on `ling_pass` (**`88.83%`**, only 56 low-entropy alerts), though it had more red-line violations (63) and struggled on lore-heavy `ch05`.
- **`v11` had the best red-line safety (`94.36%`) and fastest speed (P50 18.8 s)**, yet overall PASS fell to `80.37% / 83.19%`—because training didn't use the real production long-prompt harness, causing **overly short, quote-missing, brusque replies** (`UNDER_LENGTH` spiked to 73).

### 5. Model Soup (zero-training weight merging): a cheap middle ground
Linearly blending base and fine-tuned weights without retraining (`soup-v8-05` = 50% base + 50% `v8`) reached **`86.99%`** at `0.8` (with Chapter 4 hitting **93.47%**, a local 4B record) and **`87.85%`** at `0.55`. Useful balance, though still slightly behind pure `v8 (0.55)` at `88.96%`.

### 6. `v12` (1:1 production Prompt alignment): language quality recovered, but intent & presence red lines dipped
In `v12`, we rebuilt the 1,965 examples to **match the exact production prompt template 1:1** with lightweight SFT:
- **Good news**: `v11`'s short/quote-missing/empty-reply issues were largely cured. `v12 (0.8)` jumped to **`88.19%`** on `ling_pass` (highest among all fine-tuned models, nearly matching base), low-entropy alerts plunged from 142 to **`58`**, and empty replies hit zero.
- **Trade-off**: long plain-text generation diluted short classification prompts—`intent_hit` fell to `78.93%` (0.8), presence/banned-IP red lines rebounded to 37, and lowering temperature to `0.55` triggered more retries (`78.90%`).

---

## 5. Takeaways from This Round

Distilling a cloud-prompted children's story experience into a local 4B model across `v7–v12` made the trade-offs clear:

1. **If you need to pick a local 4B model right now**:
   - **Best overall stability & child-intent understanding**: **`v8 (temp=0.55, top_p=0.9)`** (**88.96%** PASS, **99.88%** route, **84.42%** intent);
   - **Livelier `0.8` temperature without lowering temp**: **`v9 (temp=0.8)`** (**87.61%**, P50 **20.1 s**) or zero-training **`soup-v8-05`**;
   - **Strictest red-line safety & lowest latency**: **`v11 (0.55)`** (**94.36%** zero red-line, P50 **18.8 s**);
   - **Most natural, expressive language**: **`v12 (0.8)`** (**88.19%** `ling_pass`, only **58** low-entropy alerts).
2. **If we build `v13` next**:
   - The path is clear: **keep `v12`'s 1:1 production prompt alignment** (to preserve `88%+` language quality) + **explicitly mix in short intent/routing classification samples** + **add targeted negative examples for off-scene/external-IP red lines**—or first test a zero-cost `v8 + v12` weight merge.

Full per-chapter breakdowns across all 815 cases, failure attribution matrices, and engineering notes are in [v7–v12 Full Evaluation and Training Evolution Report](./v7-v12-eval-and-training-report_EN.md).

---

## License

This repository is released under [`MITNC-1.0` (MIT + NO CLAUDE License)](./LICENSE) (SPDX: `LicenseRef-MITNC-1.0`): permissive MIT-style rights for everyone—except Anthropic, PBC and its affiliates, crawlers, and training/evaluation pipelines.
