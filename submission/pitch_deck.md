# Gridlock — Pitch Deck (8 slides)
### Flipkart × Bengaluru Traffic Police Hackathon 2.0 — Round 2
*Format: Markdown outline → drop into your slide template. Each slide has a title, on-slide content, and speaker notes.*

---

## Slide 1 — Title

# GRIDLOCK
### Traffic Violation Intelligence
**Not a better camera. A smarter enforcement layer.**

- Team: *[names]*
- Problem 3 — CV-based Traffic Violation Detection
- 🔗 Live demo: `DEMO_URL`  ·  💻 Code: `GITHUB_URL`

> **Speaker notes:** "Bengaluru already detects 25,000 violations a day. We didn't build another detector — we built the layer that turns detections into defensible, fair enforcement. And we did something unusual: we adversarially audited our own system, twice, and we'll show you the honest numbers."

---

## Slide 2 — The Problem Is Not Detection

**Bengaluru already has ITMS:** 250+ ANPR + 80 red-light cameras, ~25,000 violations/day, body-cams, and the *Public Eye* citizen app.

**So detection is a commodity.** The real, operational gaps are *after* detection:

| Gap today | Consequence |
|---|---|
| Preprocessing applied blindly (or not at all) | Blanket enhancement *hurts* clear images (−14.7% mAP, IIETA 2025) |
| CCTV / body-cam / citizen app are **siloed** | One offence → **multiple challans** → disputes, lost trust |
| **One flat confidence threshold** for everything | Wrongful auto-fines on blurred plates |
| Analytics locked behind fixed dashboards | Officers can't just *ask* the data a question |

> **Speaker notes:** "Naively rebuilding ITMS would look uninformed to this room. We targeted the four places the enforcement chain actually breaks operationally."

---

## Slide 3 — Our Four Differentiators

1. **Condition-adaptive preprocessing** — classify weather *first* (clear/fog/haze/rain), enhance *only* when it helps. Proven on the real DAWN adverse-weather dataset: blanket CLAHE *hurts* clear images; adaptive matches its gains on degraded conditions *without* the penalty.
2. **Multi-source dedup** — same plate, ±60 s, ±200 m → **one record, two evidence sources**, not two challans.
3. **Confidence-tiered routing** — `auto-challan` / `human-review` / `analytics-only`, with **asymmetric, data-calibrated** thresholds. You can't auto-fine without a verified plate.
4. **LLM natural-language analytics** — *"Which junction had the most helmet violations during morning rush?"* → SQL → answer. No filters, no dropdowns.

> **Speaker notes:** "Each twist maps to a named ITMS gap. #4 is the one nobody else will have — and it demos live."

---

## Slide 4 — From 1 to 7 Violations: a Hybrid Architecture

**A Violation Detector Registry** — every type plugs in behind one interface and feeds the same router → dedup → DB. **Adding the 8th type = one line.**

| Violation | Mechanism | How |
|---|---|---|
| Helmet | **A** Dedicated YOLO | fine-tuned YOLO11n (`no-helmet` class) |
| Triple-riding | **B** VLM | Gemini counts riders on the bike crop |
| Seatbelt | **B** VLM | Gemini on the windshield crop |
| Wrong-side driving | **C** Tracking logic | track heading vs lane reference |
| Illegal parking | **C+D** Logic + zone | dwell-time inside a no-park polygon |
| Red-light | **D** Zone + signal | stop-line crossing while signal = red |
| Stop-line | **D** Zone + signal | same machinery, distinct offence |

*4 mechanisms — dedicated YOLO, VLM, tracking-logic, zone+signal — chosen per the violation's true sensing nature (a still frame can't see motion).* Spatial types use a simple **per-camera JSON config** (no hard-coding).

> **Speaker notes:** "We didn't force one model onto all seven. The registry makes the system *extensible* — exactly the modularity ITMS's 7→13 expansion is missing."

---

## Slide 5 — Honest Results (we report the number we'd defend)

**Detection (YOLO11n, retrained leak-free — clean train *and* test):**
- **0.835 mAP@50**, **0.745 no-helmet recall** — the honest, defensible number.
- *Not* the ~0.95 the raw dataset gives — that was inflated by Roboflow train/test duplication. **We caught it in our own audit, removed the 21% of training images that duplicated the eval set, and retrained from scratch.**

**OCR cascade:** super-res → EasyOCR → Gemini — plate read-rate **13% → 38%** on hard crops, with Gemini recovering plates EasyOCR misses.

**Twist-1 benchmark (real DAWN):** adaptive ≥ blanket on every degraded condition, with **zero** clear-image penalty.

> **Speaker notes:** "A memorized 0.95 can't justify an auto-challan. We'd rather hand you a 0.835 we can fully stand behind — clean training, clean test. That honesty is the point of the next slide."

---

## Slide 6 — We Audited Our Own System (twice)

We ran **adversarial review passes** — independent skeptics trying to *refute* every result. They found real bugs. We fixed every one:

| Found | Fixed |
|---|---|
| 🔴 Train/test **data leakage** (62% overlap) | Clean de-duplicated split; honest metrics |
| 🔴 Dedup **false-merge** (distinct bikes) | Exact-plate match only |
| 🟠 VLM **hallucinated** wrong plates on tiny crops | VLM = *lead, never evidence*; never auto-challan |
| 🟠 Wrong-way **false-positives** on camera pan | Vehicle-class + min-speed gates (6 → 0) |
| 🟠 Auto-challan reachable for uncalibrated types | **Only helmet can auto-challan**; rest review-biased |

**The posture:** automated enforcement only where the model is *calibrated*; everything else is a reviewed lead. *Wrongful fines erode public trust more than missed violations.*

> **Speaker notes:** "This is our real differentiator for *this* room. A police force can deploy a system that knows the limits of its own confidence."

---

## Slide 7 — Live Demo

**One Streamlit app, three tabs:**
1. **Live Detection** — upload an image → weather → adaptive enhance → detect → OCR → route → annotated evidence.
2. **Violation Log** — filter all 7 types by date/tier/source; merged-record badges; evidence images; calibration badge per type.
3. **Analytics Chat** — *type a question in plain English* → generated SQL → answer + chart.

🔗 **`DEMO_URL`**  — also runs locally: `streamlit run src/dashboard/app.py`

> **Speaker notes:** "Live-type a question — 'compare violations across weather conditions' — and let it answer in front of them. That's the moment that lands."

---

## Slide 8 — Roadmap & Why Gridlock Wins

**Production roadmap:** calibrate the 6 uncalibrated types on labelled data · per-camera config UI · per-track VLM caching (≈5× faster video) · edge inference (YOLO11n is 5.5 MB) sending only metadata — resilient to Bengaluru's monsoon connectivity loss · DeepSORT tracking.

**Why we win this round:**
- ✅ We **don't duplicate** ITMS — we fix its operational gaps.
- ✅ **7 violations** behind an extensible registry — modularity ITMS lacks.
- ✅ **Honest, audited** numbers — deployable, defensible, trustworthy.
- ✅ The one feature nobody else has: **ask your enforcement data in plain English.**

**Gridlock: enforcement that knows when to act, when to ask, and when to abstain.**

> **Speaker notes:** "Close on trust. The Traffic Police don't need a flashier detector — they need a fairer, more extensible, more honest enforcement layer. That's Gridlock."
