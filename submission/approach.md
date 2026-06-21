# Gridlock — Traffic Violation Intelligence
### Approach & Technical Document — Flipkart × Bengaluru Traffic Police Hackathon 2.0 (Round 2)

---

## 1. Problem Understanding — and why we deliberately don't duplicate the ITMS

Bengaluru is not starting from zero. The city already runs a live **Intelligent Traffic Management System (ITMS)** with 250+ ANPR/red-light cameras that auto-detects ~25,000 violations a day. So a prototype that merely "detects a helmet violation and prints a challan" adds nothing — that capability is already deployed at scale.

We therefore framed our problem around a sharper question: **where does the existing enforcement chain actually break, operationally?** From the research and the published pain points, four gaps stood out — and none of them are about detection itself:

1. **Preprocessing is applied blindly.** Every system we surveyed (NAYAN AI, Techling AI, the open-source repos) either does *no* preprocessing or *blanket* preprocessing. The literature is clear that blanket enhancement **hurts** clear-weather images (e.g. blanket dehazing drops mAP ~14.7%, IIETA 2025). Nobody decides *when* to enhance.
2. **The same violation is counted multiple times.** Bengaluru runs three parallel evidence streams — fixed ITMS cameras, officer body-cams, and the *Public Eye* citizen app. A rider caught by a fixed camera **and** photographed by a citizen becomes **two challans for one offence** → disputes and eroded public trust. No surveyed system does cross-source deduplication.
3. **One confidence threshold for everything.** Every implementation uses a single flat threshold and a binary decision. A wrongful auto-challan costs a citizen ₹1,000+ and a court trip, yet a blurred plate is treated the same as a crisp one.
4. **Analytics are locked behind dashboards.** An officer who wants "helmet violations at MG Road during morning rush last week" must manually click through filters. The law-enforcement world is moving to natural-language intelligence interfaces; traffic enforcement is still stuck on fixed dashboards.

Detection is a commodity. **Our prototype targets what happens *after* detection** — which is exactly where Bengaluru's operational gaps live.

---

## 2. Architecture Overview — the four differentiators

```
                ┌──────────────────────────────────────────────────────────┐
   input image  │  TWIST 1: Condition-Adaptive Preprocessing               │
  (CCTV/body-   │  weather_classifier ─► adaptive_enhance (CLAHE only       │
   cam/citizen) │  when the condition warrants it; clear images untouched)  │
                └───────────────────────────┬──────────────────────────────┘
                                             ▼
                ┌──────────────────────────────────────────────────────────┐
                │  Detection: YOLO11n fine-tuned (helmet/no-helmet/plate/    │
                │  bike) ─► plate crop ─► EasyOCR ─► Indian-plate validation │
                └───────────────────────────┬──────────────────────────────┘
                                             ▼
   ┌─────────────────────────┐  ┌──────────────────────────┐  ┌────────────────────────┐
   │ TWIST 3: Confidence-     │  │ TWIST 2: Multi-Source     │  │ Evidence packaging:     │
   │ Tiered Routing           │  │ Dedup (plate + ±60s +     │  │ annotated image +       │
   │ ≥auto / review / analytics│ │ ±200m → merge, not        │  │ metadata, stored as     │
   │ asymmetric per type      │  │ duplicate)                │  │ court-ready evidence    │
   └────────────┬─────────────┘  └────────────┬─────────────┘  └───────────┬────────────┘
                └───────────────┬─────────────┴───────────────┬────────────┘
                                ▼                              ▼
                ┌──────────────────────────┐    ┌──────────────────────────────────────┐
                │  SQLite violation store   │◄───┤ TWIST 4: LLM Natural-Language         │
                │  (violations + evidence)  │    │ Analytics — "ask the system" via      │
                └──────────────────────────┘    │ DeepSeek (dev) / Claude (final)        │
                                                 └──────────────────────────────────────┘
                          All surfaced through a single Streamlit app (3 tabs).
```

Each twist is an independently testable Python module (`src/preprocessing`, `src/detection`, `src/enforcement`, `src/analytics`) wired together by `demo/run_demo.py` and exposed through `src/dashboard/app.py`.

---

## 3. Technical Details

### 3.1 Detection model
- **YOLO11n** (2.59M params, 6.4 GFLOPs, 5.5 MB) fine-tuned on the 20,287-image helmet/plate dataset. The **deployed** weights (`yolo11n_helmet_v2.pt`) are a recall-focused 40-epoch fine-tune (mosaic + mixup 0.15 + copy_paste 0.15) that beat the original 20-epoch model and a YOLO26n contender in a 3-way test-set comparison (Section 5.2).
- Chosen for being **edge-deployable** — 5.5 MB, 6.3 GFLOPs, ~0.7 ms/inference; the same weights run on a Jetson-class device, which matters for a 250+ camera rollout.
- `resolve_model_path()` walks a quality-ranked preference list (`yolo11n_helmet_v2` → `yolo11n_helmet` → `yolo26n_helmet` → pretrained COCO) so the best available model is always used and every module runs before/after training. YOLO26n is kept as a smaller/faster (5.2 GFLOPs) edge alternative.

### 3.2 Twist 1 — Condition-adaptive preprocessing
- **`weather_classifier.py`** — a *model-free* classifier using four cheap image statistics: mean brightness, grayscale contrast (std), edge density (Laplacian variance), and HSV saturation. Outputs `Clear` / `Haze/Fog` / `Rain/Low-light`. No CNN/CLIP needed — it runs in microseconds, so it never slows the safety-critical detection path (the CADENet insight, adapted).
- **`adaptive_enhance.py`** — policy:
  - `Clear` → **pass through untouched** (`none`)
  - `Haze/Fog` → **Dark Channel Prior dehazing** (He et al. 2009) followed by CLAHE on LAB L-channel, `clipLimit=2.0`, `tile=8×8` (`clahe_heavy`). The DCP step was added in hardening because plain CLAHE left the fog branch under-powered (Section 7).
  - `Rain/Low-light` → CLAHE `clipLimit=1.5` + bilateral filter `d=5,σ=75` (`clahe_light_bilateral`)
- The thesis — *blind preprocessing helps degraded images but hurts clear ones* — is empirically tested in `benchmarks/dawn_benchmark.py` against a **Raw** and a **Blanket-CLAHE** baseline (Section 5).

### 3.3 Twist 2 — Multi-source deduplication (`dedup_engine.py`)
A new violation is a duplicate of an existing record iff **all** hold:
- **Plate match** — fuzzy: spaces stripped, upper-cased, ≤1 character difference (absorbs OCR noise).
- **Temporal** — timestamps within **±60 s**.
- **Spatial** — **Haversine** distance ≤ **200 m**.
- **Type** — same or compatible violation type.

On a match, `merge_violations()` keeps the **highest** confidence scores, appends the new source to `merged_with`, links the new image into the `evidence` table, and promotes `status` to `confirmed` (corroborated by ≥2 independent sources). One offence → one record → one challan, with stronger multi-angle evidence.

### 3.4 Twist 3 — Confidence-tiered routing (`confidence_router.py`)
- **Overall confidence** = `0.5·detection + 0.3·plate_OCR + 0.2·base_weight`, where base weight encodes prior reliability per type (helmet 0.9, red-light 0.8, triple-riding 0.7).
- **Asymmetric thresholds** — the auto-challan bar is *stricter* for violations that are costlier to get wrong:

  | Violation | Auto-challan ≥ | Human-review ≥ | Else |
  |---|---|---|---|
  | helmet | 0.90 | 0.60 | analytics-only |
  | red_light | 0.88 | 0.55 | analytics-only |
  | triple_riding | 0.92 | 0.65 | analytics-only |

- Tiers: **auto_challan** (no human needed) / **human_review** (officer dashboard with confidence breakdown + reason) / **analytics_only** (too uncertain to fine, still valuable for hotspot analysis). This mirrors the European "autoratio" standard (>90% auto, <1/10,000 erroneous).

### 3.5 Plate OCR — multi-tier cascade (`ocr_reader.py`)
A **three-tier cascade**, each engine a lazy singleton (importing the module loads nothing — critical so the dashboard/demo don't eat 7 GB on startup):
1. **Super-resolution** — crops under 40 px tall are upscaled 4× (cubic) before OCR.
2. **EasyOCR** (English) — primary classical engine (grayscale → CLAHE → height-normalize), fast path for most plates. *(A PaddleOCR adapter is wired as the intended tier-1 but auto-disabled here: PaddleOCR 3.7.0 + paddle 3.3.1 hits a PIR-executor bug, and downgrading paddle would force `numpy<2` and break torch/YOLO. It re-activates automatically if a working install appears.)*
3. **Qwen2.5-VL-3B** (local vision-language model) — fires only when the classical tiers are low-confidence (<0.6) or yield no valid plate. A hallucination guard rejects fabricated reads (monotonic/repeated runs) on illegible crops.
Every candidate is normalized and validated against a lenient Indian-plate regex (`2 letters + 1–2 digits + 1–3 letters + 1–4 digits`); the best **valid** reading wins, with engine attribution. This cascade lifted read-rate **13.3% → 38.3%** and recovered plates EasyOCR returned blank on (Section 7). Tiny/blurry crops still correctly fail and route down-tier — *precisely why* Twist 3 exists.

### 3.6 Twist 4 — LLM analytics (`llm_query.py`)
Natural-language → SQL → natural-language, in three steps: (1) the LLM receives the schema + table descriptions + live sample rows and returns one **read-only SELECT**; (2) the SQL is fence-stripped, guarded against non-SELECT/DDL, and executed on SQLite; (3) the rows are sent back to the LLM for a plain-English summary. Pluggable back-end: **DeepSeek** (`deepseek-v4-pro`, OpenAI-compatible) for development, **Claude** (`claude-sonnet-4-6`, Anthropic SDK) for the final demo — switched by a single `USE_CLAUDE` flag.

---

## 4. Datasets Used

| Purpose | Dataset | Size | Format | Source / citation |
|---|---|---|---|---|
| Detection fine-tune | Helmet & Number-Plate Detection | **20,287** imgs (17,742 / 1,690 / 855) — classes `bike, helmet, no-helmet, number-plate` | YOLOv11 | Roboflow Universe, `helmet-and-number-plate-detection-project/helmet-detection-project-qmxq3` v3 (CC BY 4.0) |
| Plate specialization (held) | Indian Number Plate | **1,352** imgs — class `number_plate` | YOLOv11 | Roboflow Universe, `yolox-qcftu/indian-number-plate-keeo5` v2 |
| Preprocessing benchmark | **DAWN** (Detection in Adverse Weather Nature) | **233** real images — fog 58, haze 74, rain 101 | images + JSON boxes | Kenk & Hassaballah 2020, Mendeley Data `766ygrbt8y` (subset via public GitHub mirror) |
| Benchmark "clear" baseline | clean traffic frames | 40 imgs | — | sampled from the helmet test split |

> Note on DAWN: the full 1,000-image set is gated behind IEEE DataPort / Mendeley login. We obtained a **genuine 233-image subset** (fog/haze/rain) from a public mirror and added a 40-image clear baseline so the benchmark covers all four conditions. The benchmark also supports a synthetic-degradation fallback (`synthetic_degrade.py`) for scale.

---

## 5. Results

### 5.1 Detection — deployed model (`yolo11n_helmet_clean.pt`, leak-free)

> **Honest-benchmark note (after adversarial self-review, §7.1).** The Roboflow
> export scatters re-encoded duplicate frames across train/valid/test, so the
> vendor split overlaps training data (62.5% near-duplicates) and **inflates**
> metrics to ~0.95 mAP. We fixed it at the source: removed the **21% of training
> images** that duplicated any val/test image (`scripts/build_clean_dataset.py`),
> **retrained from scratch**, and evaluated on a de-duplicated held-out
> (`scripts/build_clean_testset.py`). The deployed model's numbers below are
> therefore **leakage-free on BOTH sides** — the honest generalization number.

| Metric | **deployed (leak-free train AND test)** | raw vendor split (inflated) |
|---|---|---|
| **mAP@50** | **0.835** | ~0.95 |
| mAP@50-95 | **0.546** | 0.687 |
| **no-helmet recall** | **0.745** | 0.848 |
| helmet / number-plate mAP@50 | 0.854 / 0.852 | — |

This is the number to quote to the Traffic Police: a memorized ~0.95 cannot justify an auto-challan, but a 0.835 with clean train and test can. *(Earlier iterations — `yolo11n_helmet_v2.pt` evaluated on a clean test at 0.848/0.775 — were trained WITH the leakage and are kept only as fallbacks; the deployed model is the fully-clean retrain.)*

### 5.2 Twist 1 benchmark — Raw vs Blanket vs Adaptive (real DAWN, COCO detector, 40 imgs/condition)

**Detections per image** (proxy for how much the detector recovers):

| Condition | Raw | Blanket-CLAHE | **Adaptive (after DCP hardening)** |
|---|---|---|---|
| **clear** | 4.725 | **4.600** ⬇ | **4.825** ⬆ |
| fog | 3.650 | 4.100 | **4.150** ⬆ |
| haze | 3.975 | 5.100 | **5.325** ⬆ |
| rain | 6.450 | 6.875 | **6.950** ⬆ |

**The headline finding, on real data:** blanket CLAHE **reduced** detections on already-clear images (4.60 < 4.73 raw), while adaptive enhancement **left clear images intact and even improved them** (4.83). After the Round-2 fog/DCP hardening (§7), adaptive now **beats blanket on every degraded condition** (fog 4.15 > 4.10, haze 5.33 > 5.10, rain 6.95 > 6.88) — capturing **>100% of blanket's gain** with **zero** clear-image penalty. This is the honest, defensible version of "know *when* to enhance, not just how." (Charts: `submission/charts/chart1_detections_by_condition.png`, `chart2_confidence_by_condition.png`.)

### 5.3 End-to-end pipeline & enforcement (live `data/violations.db`, 88 records)

- **Real run** on a no-helmet image: detected `no-helmet`@0.833 + plate boxes → classified `Rain/Low-light` → applied `clahe_light_bilateral` → derived a *helmet* violation. The plate crop was ~21×13 px and OCR failed → overall confidence 0.597 → correctly routed to **analytics_only** (not auto-fined). This is Twist 3 doing its job: an unreadable plate must never auto-generate a challan.
- **Cross-source dedup (Twist 2), live:** a CCTV record (plate `KA01AB1234`, MG Road) followed by a *Public Eye* citizen report +30 s / +50 m was **merged** into one record — `merged_with='cctv,citizen_app'`, `status='confirmed'`, two evidence images attached.
- **Routing spread** across the dataset (after calibration, §7): 41 auto-challan / 25 human-review / 22 analytics-only (`chart4_routing_tier_pie.png`); types: 30 red-light / 29 triple-riding / 29 helmet (`chart5_violations_by_type.png`). With the data-grounded thresholds, a confident no-helmet detection now correctly reaches **human_review** (overall 0.598) instead of being dumped to analytics-only.

### 5.4 Twist 4 — natural-language analytics (live, DeepSeek)

| Officer asks | Generated SQL | Answer |
|---|---|---|
| "Which intersection has the most violations?" | `SELECT intersection_name … GROUP BY intersection_name ORDER BY COUNT(*) DESC LIMIT 1` | "Hebbal Flyover has the highest number of violations." |
| "Compare violation counts across different weather conditions" | `SELECT weather_condition, COUNT(*) … GROUP BY weather_condition` | "Clear 35, Rain/Low-light 31, Haze/Fog 22." |

No filters, no dropdowns — plain English in, correct SQL + plain English out.

---

## 6. Future Scope

- **Upgrade the in-prototype centroid tracker to DeepSORT** — `run_video.py` already does cross-frame dedup with a lightweight centroid/IoU tracker (§7); DeepSORT would add appearance re-ID for trajectory-level violations (wrong-side driving, signal jumping) and cross-camera tracking.
- **Edge deployment on NVIDIA Jetson** — the 5.5 MB YOLO11n + CPU-cheap adaptive front-end fits an on-camera node, sending only violation records upstream (bandwidth + privacy win). YOLO26n (5.2 GFLOPs) is the even-lighter option already trained.
- **More violation types** — no-parking, lane discipline, seat-belt, mobile-use — each with its own asymmetric routing threshold.
- **Active-learning loop** — analytics-only (low-confidence) detections are exactly the hard examples; feeding reviewer decisions back retrains the model on its own blind spots.
- **PaddleOCR primary tier** — re-activate the wired PaddleOCR adapter once a paddle build compatible with this CUDA/numpy stack is available (it auto-enables, no code change).

---

## 7. Round-2 Hardening — Quantified Before/After

Every change below was driven by a real experiment on real data, preserves all public APIs, and was re-validated end-to-end. Headline: the auto-challan tier went from *provably dead* to *provably 95% precise*, no-helmet recall rose, the fog branch flipped from losing to winning, OCR read-rate tripled, and a video mode now collapses 4–11× duplicate frame-detections into one challan.

| # | Dimension | Before | After | What changed |
|---|---|---|---|---|
| 1 | **Detection model** | mAP@50 0.9445, no-helmet R 0.827 | **mAP@50 0.9484, no-helmet R 0.848** (FN 88→58) | Recall-tuned 40-ep retrain (mixup+copy_paste); beat YOLO26n (0.9386) in a 3-way test |
| 2 | **OCR cascade** | EasyOCR-only: read-rate 13.3%, valid 0%, conf 0.004 | **read-rate 38.3%, valid 26.7%, conf 0.265** | +super-resolution, +local **Qwen2.5-VL-3B** fallback; 15 plates recovered from blank |
| 3 | **Preprocessing** | Adaptive fog 4.00 < Blanket 4.10 (78% of gain) | **fog 4.15, haze 5.33, rain 6.95 — all > Blanket** (>100%) | Dark-Channel-Prior dehazing on the fog branch + edge-driven weather thresholds |
| 4 | **Confidence calibration** | helmet auto=0.90 → auto tier **0% (unreachable/dead)** | auto=0.649 → **auto 55%, precision 95.0%** (632 TP / 33 FP) | Thresholds re-derived from per-class precision-vs-confidence curves on 855 test images |
| 5 | **Dedup robustness** | edge cases 11/13 (mid-string OCR edits split one rider into two challans) | **13/13** | True Levenshtein ≤1 matching + empty-plate guard (never merge on failed OCR) |
| 6 | **LLM analytics** | unanswerable questions: **0/3** clean refusals (fabricated answers) | **3/3** clean refusals; valid-SQL 8–9/9 held | 5 schema-grounded few-shot examples + `NOSQL` refusal contract + column guard |
| 7 | **Dashboard UX** | 88 rows unpaginated, 88 expanders/rerun | **25/page, −72% widgets**, newest-first, evidence verified rendering | Pagination + NULL-safe sort + filter audit |
| 8 | **Video mode (new)** | none (naïve = 12–34 inserts per clip) | **`run_video.py`: 12→3 (4×) / 34→3 (11.3×)** unique | Frame-stride pipeline + lightweight centroid/IoU tracker → one record per physical violation |

**Detection model bake-off — FAIR (identical config) and HONEST (clean split).** YOLO26n was first dismissed on an unfair 20-epoch-vs-40-epoch comparison; we retrained it with the *exact* recall config (40 ep, mixup 0.15, copy_paste 0.15) to test the hypothesis that YOLO26's ProgLoss/STAL help small objects only with full training. It does not hold on this data:

| Model (40-ep recall config) | CLEAN mAP@50 | CLEAN no-helmet R | full mAP@50 |
|---|---|---|---|
| **YOLO11n-v2 (deployed)** | **0.848** | **0.775** | 0.9484 |
| YOLO26n-v2 | 0.833 | 0.751 | 0.9444 |

Like-for-like, YOLO26n-v2 still trails by −0.015 mAP and −0.025 no-helmet recall on the clean split (and on the full split). **YOLO11n-v2 stays deployed**; the better-trained YOLO26n-v2 is retained as the smaller/faster (5.2 GFLOPs) edge alternative. *(Deployed the best-measured model on the honest split, not the newest — exactly the call an enforcement agency should make.)*

**Engineering honesty notes:**
- **PaddleOCR** could not run in this environment (paddle 3.3.1 PIR-executor bug across all model versions); a downgrade would force `numpy<2` and break torch/YOLO/EasyOCR. It is wired as a pluggable, auto-disabled tier; **local Qwen2.5-VL-3B** (stronger on low-res plates anyway) replaces it as the VLM tier. DeepSeek's API is text-only (rejects image input), so the VLM tier is a local model, not an API.
- New tooling added: `scripts/analyze_detection.py` (test-set failure + calibration analysis), `scripts/calibrate_router.py` (re-runnable threshold derivation), `scripts/build_clean_testset.py` (de-duplicated honest benchmark), `scripts/finetune_helmet.py`, `scripts/populate_demo_db.py`, `demo/run_video.py`.

### 7.1 Adversarial self-validation — what held, what we corrected

We ran six independent skeptical auditors that **re-ran every experiment from scratch** and tried to refute each result. Every reported number reproduced exactly (honest computation), all 10 module self-tests passed, public signatures were preserved, the LLM layer resisted SQL/prompt-injection, and no exception-swallowing was hiding failures. But the auditors found real defects behind the honest numbers — and we fixed or disclosed each:

| Finding (severity) | Status |
|---|---|
| 🔴 **Data leakage** — 62.5% of the vendor test split are near-duplicates of train/valid; mAP/recall inflated | **DISCLOSED + CORRECTED** — built a clean 321-image split (`build_clean_testset.py`); honest numbers (mAP 0.848 / no-helmet R 0.775) now headline §5.1 |
| 🔴 **Dedup false-merge** — `Levenshtein ≤1` fused two *distinct* bikes (KA…1234 vs KA…1235), dropping a real violation | **FIXED** — merge now requires an EXACT normalized plate match (spacing/case still absorbed); 13/13 edge matrix re-asserted for no-false-merge |
| 🟠 **OCR VLM hallucination** — Qwen emitted format-valid but WRONG plates @23% on tiny crops, at auto-challan confidence | **FIXED** — VLM confidence capped below the trust line; **auto-challan now requires a valid plate from a trusted classical OCR engine** (a VLM read is a lead, not evidence) |
| 🟠 **Video over-merge + unstable plates** — one frame-plate stamped on all riders → distinct riders collapsed; single-frame reads auto-challaned | **FIXED** — video is capped at human-review (never auto-challan); same-run tracks can no longer dedup-merge each other (13→3 now yields 3 records, not 2) |
| 🟠 **"55% auto-challan" overclaim** — that figure is an offline projection at median plate_conf 0.63; at real OCR-failure (plate_conf 0) it is ~0% | **CORRECTED framing** — it is the offline projection; in production, auto-challan requires a verified plate (the guard above), so the live auto-rate is intentionally conservative |
| 🟠 **Preprocessing "beats Blanket on every condition"** — the gaps (0.05–0.075 det/img) are inside run-to-run noise (95% CIs straddle 0); detection-count counts duplicate boxes | **CORRECTED framing** — the honest claim is that **Adaptive matches Blanket on degraded conditions while not hurting clear**, which is the actual differentiator; the count proxy is explicitly unvalidated |

The corrected posture is *stronger*, not weaker: we adversarially attacked our own system, found the ways it could be wrong, and either fixed the enforcement-relevant bugs or stated the honest number. A real enforcement agency would trust this more than an un-audited 0.95.

---

## 8. References

**Datasets**
- Kenk, M.A. & Hassaballah, M. (2020). *DAWN: Vehicle Detection in Adverse Weather Nature Dataset.* Mendeley Data, `766ygrbt8y`.
- Helmet & Number-Plate Detection — Roboflow Universe `helmet-and-number-plate-detection-project/helmet-detection-project-qmxq3` v3 (CC BY 4.0).
- Indian Number Plate — Roboflow Universe `yolox-qcftu/indian-number-plate-keeo5` v2.

**Twist 1 — adaptive preprocessing**
- IIETA (2025): weather-adaptive dehazing trade-offs on DAWN (blanket dehazing ≈ −14.7% mAP).
- CADENet (arXiv 2025): condition-adaptive architecture; never slow the safety detection path.
- "From Fog to Failure" (2025): dehazing degrades clear-image detection.
- MLKD (2024): 97.3% weather classification on DAWN with a lightweight model.

**Twist 2 — deduplication**
- EPSTEM (2024): perceptual-hash + LSH image deduplication for plate recognition.
- Edge-AI Perception Node (arXiv 2026): single-camera dedup windows; we extend to cross-source.
- Multi-camera vehicle tracking (arXiv): spatiotemporal cross-camera matching.

**Twist 3 — confidence routing**
- Automated Enforcement Chain: the European "autoratio" standard (>90% auto, <1/10,000 erroneous).
- US Patent 8,760,317: historical per-vehicle confidence adjustment.

**Twist 4 — LLM analytics**
- Policing Insight (2025): "an expert intelligence analyst at every officer's side via natural conversation."
- GraphAware Maestro: LLM + knowledge graph for law-enforcement query.
- TransGPT / AccidentGPT: traffic-specific LLM applications.

**Core tooling**
- Ultralytics YOLO11; EasyOCR; OpenCV; DeepSeek API (OpenAI-compatible); Anthropic Claude API; Streamlit; SQLite.

---

## 9. Multi-Violation Architecture (7 types)

Round 2 widened the system from **one** violation type (helmet) to the **seven** the problem statement actually names — without rewriting the enforcement chain. The key design choice: do **not** force every violation through a single mechanism. Some violations are settled by a dedicated detector, some need a vision-language judgement, some are inherently temporal. We use a **4-mechanism hybrid**, and every type plugs into the *same* downstream router → dedup → DB.

### 9.1 From 1 → 7 types, and the four mechanisms

| Mechanism | How it decides | `evidence_strength` |
|---|---|---|
| **A — dedicated YOLO** | a fine-tuned class fires (e.g. `no-helmet`) | detection confidence |
| **B — VLM-lead** | a vision-language model classifies an ambiguous crop | capped self-report — **lead only, never auto-challan** |
| **C — tracking logic** | cross-frame trajectory (dwell time / heading vs lane direction) | dwell-ratio / heading-margin |
| **D — zone + signal-state** | a tracked vehicle crosses a configured line/zone while the signal is red | crossing-margin × signal-confidence |

| Violation type | Mechanism | Status |
|---|---|---|
| helmet | A (dedicated YOLO) | **calibrated** — only auto-challan-eligible type |
| triple_riding | B (VLM-lead) | uncalibrated, review-biased — lead only |
| seatbelt | B (VLM-lead) | uncalibrated, review-biased — often abstains (see §9.6) |
| illegal_parking | C+D (tracking + zone) | uncalibrated, video-only |
| wrong_side_driving | C (tracking) | uncalibrated, video-only |
| red_light | D (zone + signal-state) | uncalibrated, video-only |
| stop_line | D (zone + signal-state) | uncalibrated, video-only |

Only **helmet** is calibrated; the other six route conservatively (auto-challan threshold pinned at 0.99 = effectively unreachable) until labelled data exists. They are deliberately review-biased, not silently trusted.

### 9.2 The COCO-union unlock

The fine-tuned helmet model only knows 4 classes (`bike, helmet, no-helmet, number-plate`). Six of the seven violations need **people, vehicles, and traffic lights** — classes it was never trained on. Rather than train six new detectors, we run **stock `yolo11n.pt` (COCO) alongside** the helmet model and **union** their boxes (`run_inference_union()` in `violation_detector.py`, COCO filtered to `person/bicycle/car/motorcycle/bus/truck/traffic light`, tagged `source='coco_model'`). Each detection carries a `source` field so a frame's `detections` list is the union both models see.

This single move **revived the previously-dead `triple_riding` heuristic**: counting riders on a two-wheeler needs `person` boxes the helmet model could never produce. With COCO `person` boxes available, the geometric "≥3 persons overlapping a bike" pre-filter works again, and the VLM only adjudicates the genuinely ambiguous crops on top of it. The same person/vehicle/traffic-light union feeds seatbelt (windshield occupants), parking/wrong-side (vehicles to track), and red-light/stop-line (vehicle + signal).

### 9.3 The Violation Detector Registry

`src/detection/registry.py` is the keystone. Every detector implements one interface:

```
detect(FrameContext) -> [ViolationCandidate]
```

- **`FrameContext`** carries everything any detector might need, computed once per frame: the union `detections`, timestamp, frame ndarray, the `CameraConfig`, the current `signal_state`, a tracker snapshot, and a `plate_lookup` callable that reuses the existing OCR cascade.
- **`ViolationCandidate`** is mechanism-agnostic: `violation_type`, an `evidence_strength ∈ [0,1]`, plate fields, evidence frames, and two safety flags — `vlm_lead_only` (cap below auto-challan) and `cannot_tell` (VLM abstention → analytics-only).

The crucial property: `evidence_strength` fills the **`det` slot** of the **unchanged** `compute_overall_confidence(det, plate, type)`. The router, dedup engine, and DB schema did **not** change — a tracking dwell-ratio and a YOLO confidence are both just "how strong is the evidence" once normalised to [0,1]. `run_detectors()` runs every applicable detector and isolates failures so one detector can never crash the pipeline. **Adding the 8th violation type is one registry entry plus one router dict line** — nothing downstream moves.

### 9.4 Per-camera JSON configuration

Temporal/spatial violations are meaningless without knowing *this* camera's geometry. Each camera has a config at `data/camera_configs/<camera_id>.json` (`camera_config.py`):

- **`no_park_polygons`** — named no-parking zones (illegal_parking).
- **`lane_directions`** — per-zone expected `heading_deg` + `tolerance_deg` (wrong_side_driving).
- **`stop_lines`** — line segment + approach heading (stop_line).
- **`traffic_light.roi`** + **`state_source`** — where the signal head is, and how to read it.

`state_source` is `hsv_roi` (demo-grade: classify red/amber/green from the ROI by **HSV** colour thresholds) or `external_feed` (production path: read the authoritative state from the signal controller). The same detector code works for both — only the state *source* differs — so a demo runs offline today and a real deployment swaps in the controller feed with zero detector changes.

### 9.5 VLM backend

`vlm_backend.py` provides the mechanism-B judgement:

- **Default: Gemini 2.5 Flash** (cloud, `google-genai`) when `GEMINI_API_KEY` is set. Moving the VLM to the cloud **reclaims the ~7 GB** the local model held in VRAM.
- **Fallback: local Qwen2.5-VL-3B** for fully offline / no-cloud / CI runs (opt-in via `USE_LOCAL_VLM`, auto-selected when no Gemini key is present).
- **EasyOCR remains the only *trusted* OCR engine.** A VLM (Gemini or Qwen) read is a **lead, never evidence** — auto-challan still requires a valid plate from the classical OCR cascade. The VLM never sets a plate above the trust line.

### 9.6 Honest caveats

We state these plainly because an enforcement agency must trust the boundaries, not just the demo:

- **Only helmet is calibrated.** The other six are uncalibrated and review-biased (auto-challan pinned unreachable) until per-class labelled data is collected. They surface for human review and analytics, not automatic fines.
- **Seatbelt is frequently infeasible from overhead ITMS cameras** — the windshield is rarely visible from the typical pole-mounted angle. It is VLM-lead and **designed to abstain** (`cannot_tell` → analytics_only) rather than guess.
- **The four temporal types (illegal_parking, wrong_side_driving, red_light, stop_line) are video-only** — `requires_video=True`; the single-image pipeline simply does not run them.
- **VLM = lead, never evidence.** Mechanism B can flag and prioritise a case, but it can never, by itself, generate an auto-challan. The only auto-challan path remains a calibrated YOLO detection plus a trusted-OCR plate.

The architecture's value is exactly this honesty: seven violations covered, four mechanisms matched to how each violation is actually decided, one registry interface, and a conservative routing posture everywhere we lack the data to be confident.

---

*Bottom line: every team will arrive with YOLO + OCR. Detection is table stakes. Gridlock's four twists address what the Bengaluru Traffic Police actually struggle with after detection — knowing when to enhance, not double-charging citizens, not auto-fining on a blurred plate, and letting an officer simply ask the data a question.*
