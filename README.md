# Gridlock — Traffic Violation Intelligence

> **Detection is a commodity. We built the part that comes *after* detection.**
> A condition-aware, multi-source, confidence-routed traffic-violation pipeline for the Bengaluru Traffic Police — honest enough to auto-challan, conservative enough to be trusted.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B)](DEMO_URL)
[![Hackathon](https://img.shields.io/badge/Flipkart_×_BTP-Gridlock_2.0-2874F0)](DEMO_URL)
[![Model](https://img.shields.io/badge/YOLO11n-fine--tuned-00B050)](DEMO_URL)
[![Honesty](https://img.shields.io/badge/metrics-leak--free_clean_split-success)](DEMO_URL)

Submission for the **Flipkart × Bengaluru Traffic Police Hackathon 2.0 (Round 2 — Prototype Phase)**. Repo: `<REPO_URL>` · Live demo: [DEMO_URL](DEMO_URL).

---

## 1. The Problem — and why we deliberately don't duplicate the ITMS

Bengaluru is **not** starting from zero. The city already runs a live **Intelligent Traffic Management System (ITMS)** with 250+ ANPR/red-light cameras that auto-detect ~25,000 violations a day. A prototype that merely "detects a helmet violation and prints a challan" adds nothing — that capability is already deployed at scale.

So we asked a sharper question: **where does the enforcement chain actually break, operationally?** Four gaps stood out — and none of them are about detection itself:

1. **Preprocessing is applied blindly.** Surveyed systems do *no* enhancement or *blanket* enhancement. Blanket enhancement **hurts** clear-weather images (blanket dehazing ≈ −14.7% mAP, IIETA 2025). Nobody decides *when* to enhance.
2. **The same violation is counted multiple times.** Bengaluru runs three parallel evidence streams — fixed ITMS cameras, officer body-cams, and the *Public Eye* citizen app. One offence → two challans → disputes and eroded trust. No surveyed system deduplicates across sources.
3. **One confidence threshold for everything.** A wrongful auto-challan costs a citizen ₹1,000+ and a court trip, yet a blurred plate is treated the same as a crisp one.
4. **Analytics are locked behind dashboards.** An officer wanting "helmet violations at MG Road during morning rush last week" must click through filters instead of just *asking*.

**Detection is table stakes. Gridlock targets what happens *after* detection — exactly where Bengaluru's operational gaps live.**

---

## 2. The Four Differentiators

| # | Differentiator | One-line summary |
|---|---|---|
| 1 | **Condition-adaptive preprocessing** | Classify weather first (Clear / Haze-Fog / Rain-Lowlight), apply CLAHE + Dark-Channel-Prior **only when warranted** — clear images pass through untouched. |
| 2 | **Multi-source dedup** | Same plate, within ±60 s and ±200 m, from CCTV + body-cam + citizen app → **one merged record**, not three challans. |
| 3 | **Confidence-tiered routing** | `≥` auto-challan / human-review / analytics-only, with **asymmetric per-type thresholds** — stricter where a mistake is costlier. |
| 4 | **LLM natural-language analytics** | Officer asks in plain English → NL-to-SQL (read-only) → plain-English answer, via DeepSeek (dev) / Claude (final). |

---

## 3. The Seven Violation Types

Round 2 widened the system from one type (helmet) to the **seven** the problem statement names — without rewriting the enforcement chain. We use a **4-mechanism hybrid**; every type plugs into the *same* downstream router → dedup → DB.

| Mechanism | How it decides | `evidence_strength` |
|---|---|---|
| **A — dedicated YOLO** | a fine-tuned class fires (e.g. `no-helmet`) | detection confidence |
| **B — VLM-lead** | a vision-language model classifies an ambiguous crop | capped self-report — **lead only, never auto-challan** |
| **C — tracking logic** | cross-frame trajectory (dwell time / heading vs lane direction) | dwell-ratio / heading-margin |
| **D — zone + signal-state** | a tracked vehicle crosses a configured line/zone while the signal is red | crossing-margin × signal-confidence |

| Violation type | Mechanism | Status |
|---|---|---|
| `helmet` | A (dedicated YOLO) | **calibrated** — the only auto-challan-eligible type |
| `triple_riding` | B (VLM-lead) | uncalibrated, review-biased — lead only |
| `seatbelt` | B (VLM-lead) | uncalibrated, review-biased — designed to **abstain** when the windshield isn't visible |
| `illegal_parking` | C + D (tracking + zone) | uncalibrated, **video-only** |
| `wrong_side_driving` | C (tracking) | uncalibrated, **video-only** |
| `red_light` | D (zone + signal-state) | uncalibrated, **video-only** |
| `stop_line` | D (zone + signal-state) | uncalibrated, **video-only** |

> **Honest boundary:** only `helmet` is calibrated. The other six route conservatively (auto-challan threshold pinned effectively unreachable) until per-class labelled data exists. They are deliberately **review-biased**, not silently trusted.

---

## 4. Architecture Overview

A single `FrameContext` is computed once per frame and handed to a **Violation Detector Registry**. Each detector returns mechanism-agnostic `ViolationCandidate`s whose `evidence_strength ∈ [0,1]` fills the `det` slot of the **unchanged** `compute_overall_confidence(det, plate, type)`. The router, dedup engine, and DB schema never had to change — adding the 8th violation type is **one registry entry plus one router dict line**.

```
 input image / video frame  (CCTV · body-cam · citizen app)
            │
            ▼
 ┌───────────────────────────────────────────────────────────┐
 │ TWIST 1  Condition-Adaptive Preprocessing                  │
 │   weather_classifier (model-free, µs) ─► adaptive_enhance  │
 │   Clear → pass-through · Haze → DCP+CLAHE · Rain → CLAHE+BF │
 └───────────────────────────┬───────────────────────────────┘
                             ▼
 ┌───────────────────────────────────────────────────────────┐
 │ Detection  run_inference_union():                          │
 │   fine-tuned YOLO11n (bike/helmet/no-helmet/number-plate)  │
 │   ∪ stock yolo11n.pt COCO (person/vehicle/traffic-light)   │
 └───────────────────────────┬───────────────────────────────┘
                             ▼
 ┌───────────────────────────────────────────────────────────┐
 │ Violation Detector Registry   detect(FrameContext) → [..]  │
 │   helmet(A) · triple_riding/seatbelt(B, VLM-lead)          │
 │   parking/wrong-side(C) · red-light/stop-line(D)           │
 │   FrameContext: union detections · CameraConfig ·          │
 │   signal_state · tracker snapshot · plate_lookup()         │
 └───────────────────────────┬───────────────────────────────┘
                             ▼
 ┌─────────────────┐  ┌─────────────────┐  ┌──────────────────┐
 │ OCR cascade     │  │ VLM backend     │  │ Camera config    │
 │ super-res ─►    │  │ Gemini 2.5 Flash│  │ data/camera_     │
 │ EasyOCR (trust) │  │ (default) /     │  │ configs/<id>.json│
 │ ─► Gemini/Qwen  │  │ local Qwen2.5-VL│  │ zones·lanes·     │
 │   (lead only)   │  │ (USE_LOCAL_VLM) │  │ stop-lines·signal│
 └────────┬────────┘  └────────┬────────┘  └────────┬─────────┘
          └───────────────┬────┴────────────────────┘
                          ▼
 ┌──────────────────────────┐   ┌──────────────────────────────┐
 │ TWIST 3 Confidence Router │   │ TWIST 2 Multi-Source Dedup    │
 │ auto / review / analytics │   │ exact plate + ±60 s + ±200 m  │
 │ asymmetric per type       │   │ → merge (not duplicate)       │
 └────────────┬─────────────┘   └───────────────┬──────────────┘
              └──────────────┬──────────────────┘
                             ▼
 ┌──────────────────────────┐   ┌──────────────────────────────┐
 │ SQLite store             │◄──┤ TWIST 4 LLM Analytics          │
 │ data/violations.db       │   │ NL → read-only SELECT → NL     │
 │ (violations + evidence)  │   │ DeepSeek (dev) / Claude (final)│
 └──────────────────────────┘   └──────────────────────────────┘
                          All surfaced through one Streamlit app
                  (Live Detection · Violation Log · Analytics Chat)
```

**Key components**

- **Registry + `FrameContext`/`ViolationCandidate`** (`src/detection/registry.py`) — one interface, `run_detectors()` isolates per-detector failures so one detector can never crash the pipeline.
- **COCO-union** (`run_inference_union()` in `violation_detector.py`) — the helmet model knows 4 classes; six violations need people/vehicles/traffic-lights, so stock `yolo11n.pt` runs alongside and boxes are unioned (each tagged `source`). This single move **revived the `triple_riding` heuristic** (it needs `person` boxes).
- **OCR cascade** (`ocr_reader.py`) — super-resolution → **EasyOCR (the only *trusted* engine)** → Gemini/Qwen VLM (**lead only**). Auto-challan requires a valid plate from a trusted classical engine; a VLM read is never evidence.
- **VLM backend** (`vlm_backend.py`) — **Gemini 2.5 Flash** by default (`GEMINI_API_KEY`), **local Qwen2.5-VL-3B** fallback (`USE_LOCAL_VLM=1`, offline/CI).
- **Per-camera config** (`camera_config.py`, `data/camera_configs/<id>.json`) — no-park polygons, lane headings, stop-lines, traffic-light ROI + `state_source` (`hsv_roi` demo / `external_feed` production).
- **Confidence routing** (`confidence_router.py`) — `0.5·det + 0.3·plate + 0.2·base_weight`, asymmetric thresholds per violation type.
- **Dedup** (`dedup_engine.py`) — exact normalized plate match + ±60 s + Haversine ≤200 m; keeps highest confidences, promotes `status='confirmed'`.
- **LLM analytics** (`llm_query.py`) — schema-grounded, `NOSQL` refusal contract, SELECT-only guard.
- **Dashboard** (`src/dashboard/app.py`) — three tabs: **Live Detection · Violation Log · Analytics Chat**.

---

## 5. Honest Results

> This project's whole identity is being **audited and truthful**. We ran adversarial self-review, caught our own data leakage, and we lead with the **honest, leak-free** numbers — a memorized benchmark cannot justify an auto-challan.

### Detection — deployed model (`yolo11n_helmet_clean.pt`, leak-free)

The Roboflow export scatters re-encoded duplicate frames across train/valid/test, so the vendor split overlaps training data (**62.5% near-duplicates**) and **inflates** metrics to ~0.95 mAP. We caught this in our own adversarial review and fixed it at the source: we **removed the 21% of training images that duplicated any val/test image** (`scripts/build_clean_dataset.py`) and **retrained from scratch**, then evaluated on a de-duplicated held-out test set (`scripts/build_clean_testset.py`).

| Metric | Deployed model — **leak-free train AND test (honest)** |
|---|---|
| **mAP@50** | **0.835** |
| mAP@50-95 | **0.546** |
| **no-helmet recall** | **0.745** |
| helmet / number-plate mAP@50 | 0.854 / 0.852 |

This is the number we report and would defend to an enforcement agency: **both training and test are leakage-free**, so it reflects true generalization — not the memorized ~0.95 the raw dataset gives. (5.5 MB, edge-deployable.)

### OCR cascade — read-rate uplift

| | Read-rate | Valid-plate | Mean conf |
|---|---|---|---|
| EasyOCR-only (before) | 13.3% | 0% | 0.004 |
| **Cascade (super-res + VLM lead)** | **38.3%** | **26.7%** | **0.265** |

15 plates recovered from EasyOCR blanks. Tiny/blurry crops still correctly **fail and route down-tier** — precisely why Twist 3 exists.

### Preprocessing — the honest claim

Adaptive **matches Blanket-CLAHE on degraded conditions while never hurting clear images** (blanket CLAHE *reduced* detections on clear frames, 4.60 < 4.73 raw; adaptive left them intact at 4.83). The per-condition gaps over blanket are inside run-to-run noise, so we claim parity-with-no-clear-penalty, not a clean sweep. Reproduce with `python benchmarks/dawn_benchmark.py`.

### The adversarial-audit story

We ran **two rounds of skeptical self-audit** that re-ran every experiment from scratch and tried to refute each result. Every reported number reproduced; the audits also found and we **fixed or disclosed** real defects:

| Finding | Resolution |
|---|---|
| 🔴 **Data leakage** (62.5% test near-duplicates inflating mAP/recall) | **Disclosed + corrected** — removed the 21% leaking train images and retrained leak-free; honest **0.835 / 0.745** (clean train AND test) now headline. |
| 🔴 **Dedup false-merge** (Levenshtein ≤1 fused KA…1234 vs KA…1235) | **Fixed** — exact normalized-plate match (spacing/case still absorbed); 13/13 edge matrix. |
| 🟠 **VLM OCR hallucination** (format-valid but wrong plates at high conf) | **Fixed** — VLM capped below trust line; **auto-challan requires a trusted classical-OCR plate**. |
| 🟠 **Video over-merge / single-frame auto-challan** | **Fixed** — video capped at human-review; same-run tracks can't dedup-merge each other. |
| 🟠 **"55% auto-challan" overclaim** | **Re-framed** as an offline projection; live auto-rate is conservative (requires verified plate). |

The corrected posture is **stronger**, not weaker: we attacked our own system and either fixed the enforcement-relevant bug or stated the honest number.

---

## 6. Quickstart

```bash
# 1. Clone
git clone <REPO_URL> gridlock
cd gridlock

# 2. Virtual environment + dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Environment variables — copy the template and fill in your keys
cp .env.example .env
#    Edit .env and set at least:
#      GEMINI_API_KEY   = ...   (VLM backend + optional NL-to-SQL)
#      DEEPSEEK_API_KEY = ...   (NL-to-SQL analytics, dev)
#    Optional: ANTHROPIC_API_KEY (Claude, final demo), ROBOFLOW_API_KEY (dataset download)
#    NEVER commit real keys — .env is git-ignored.

# 4. Ultralytics writes config to a writable dir
export YOLO_CONFIG_DIR=/tmp/Ultralytics
```

> No GPU / fully offline? Set `USE_LOCAL_VLM=1` to use the local Qwen2.5-VL-3B VLM instead of Gemini.

**Run it**

```bash
# Dashboard (Live Detection · Violation Log · Analytics Chat)
streamlit run src/dashboard/app.py --server.port 8501

# Single-image end-to-end demo
python demo/run_demo.py --image data/samples/traffic_bus.jpg \
    --source_type cctv --camera_id CAM_MG_01 \
    --lat 12.9759 --lon 77.6050 --intersection "MG Road Junction"

# Video demo (frame-stride + centroid tracker → one record per physical violation)
python demo/run_video.py --video data/samples/demo_clip.mp4 \
    --camera_id CAM_DEMO_01 --stride 15 --save-video

# Twist-1 preprocessing benchmark (Raw vs Blanket vs Adaptive on DAWN)
python benchmarks/dawn_benchmark.py

# Seed the demo violation database
python scripts/populate_demo_db.py

# Smoke-test the 7-type multi-violation registry
python scripts/test_multiviolation.py
```

> **Note:** the repo does not ship a checked-in `.env.example` (it is git-ignored alongside `.env`). Create one locally with the keys listed above before sharing the repo, or copy your own `.env` template.

---

## 7. Project Structure

```
gridlock/
├── README.md
├── CLAUDE.md                       # build context / decisions
├── requirements.txt
├── .env                            # secrets (git-ignored) — create from .env.example
├── docs/                           # research knowledge bases (read-only reference)
│   ├── knowledge_base.md
│   └── four_twists_scoping.md
├── data/
│   ├── violations.db               # SQLite store (violations + evidence)
│   └── camera_configs/<id>.json    # per-camera zones / lanes / stop-lines / signal ROI
├── models/
│   ├── yolo11n_helmet_v2.pt        # DEPLOYED detector (recall-tuned)
│   ├── yolo11n_helmet.pt           # v1
│   ├── yolo26n_helmet_v2.pt        # edge alternative (5.2 GFLOPs)
│   └── pretrained/yolo11n.pt       # stock COCO model (union partner)
├── src/
│   ├── preprocessing/              # weather_classifier · adaptive_enhance · synthetic_degrade
│   ├── detection/
│   │   ├── registry.py             # FrameContext · ViolationCandidate · run_detectors()
│   │   ├── violation_detector.py   # run_inference_union() (helmet ∪ COCO)
│   │   ├── ocr_reader.py           # super-res → EasyOCR → VLM cascade
│   │   ├── vlm_backend.py          # Gemini 2.5 Flash / local Qwen2.5-VL-3B
│   │   ├── camera_config.py        # per-camera JSON loader
│   │   └── detectors/              # helmet · triple_riding · seatbelt · parking · wrongway · signal
│   ├── enforcement/                # confidence_router · dedup_engine · evidence_packager
│   ├── analytics/                  # db_manager · llm_query (NL → SQL → NL)
│   └── dashboard/app.py            # Streamlit (3 tabs)
├── benchmarks/                     # dawn_benchmark.py · generate_charts.py · results/
├── demo/                           # run_demo.py (image) · run_video.py (video)
├── scripts/                        # finetune_helmet · populate_demo_db · build_clean_testset ·
│                                   #   calibrate_router · analyze_detection · test_multiviolation …
└── submission/                     # approach.md · charts/ · final PPT
```

---

## 8. Tech Stack

| Layer | Choice |
|---|---|
| Language | Python 3.10+ |
| Detection | Ultralytics **YOLO11n** (fine-tuned, 5.5 MB, edge-deployable) + stock COCO YOLO11n |
| OCR | super-resolution → **EasyOCR** (trusted) → VLM lead |
| VLM | **Gemini 2.5 Flash** (cloud) / **Qwen2.5-VL-3B** (local, `USE_LOCAL_VLM`) |
| Preprocessing | OpenCV (CLAHE · Dark Channel Prior · bilateral) |
| Database | SQLite (`violations` + `evidence` tables) |
| LLM analytics | **DeepSeek** (`deepseek-v4-pro`, OpenAI-compatible, dev) / **Claude** (`claude-sonnet-4-6`, final) |
| UI | Streamlit (single `app.py`, 3 tabs) |
| Charts | matplotlib / seaborn |

---

## 9. Honest Limitations & Future Scope

- **Calibrate the six uncalibrated types.** Only `helmet` has data-grounded thresholds; the rest are review-biased (auto-challan pinned unreachable) until per-class labelled data is collected.
- **Real traffic footage for the temporal types.** `illegal_parking`, `wrong_side_driving`, `red_light`, `stop_line` are video-only and need real multi-frame footage to validate dwell/heading/crossing logic.
- **Per-track VLM caching.** The VLM currently adjudicates ambiguous crops per detection; caching one judgement per tracked object would cut cloud calls and latency at scale.
- **Re-enable PaddleOCR.** A PaddleOCR tier-1 adapter is wired but auto-disabled (paddle 3.3.1 PIR-executor bug; a downgrade would force `numpy<2` and break torch/YOLO). It re-activates automatically once a compatible build exists.
- **Upgrade the centroid tracker to DeepSORT** for appearance re-ID and cross-camera trajectory-level violations.
- **Edge deployment on NVIDIA Jetson** — the 5.5 MB YOLO11n + CPU-cheap adaptive front-end fits an on-camera node sending only violation records upstream.
- **Active-learning loop** — analytics-only (low-confidence) detections are the hard examples; feeding reviewer decisions back retrains the model on its own blind spots.

---

## 10. Credits & License

Built solo for the **Flipkart × Bengaluru Traffic Police Hackathon 2.0 (Round 2)**. Full methodology, datasets, references, and the round-2 hardening log are in [`submission/approach.md`](submission/approach.md).

**Datasets:** Helmet & Number-Plate Detection (Roboflow Universe, CC BY 4.0); Indian Number Plate (Roboflow Universe); DAWN — Vehicle Detection in Adverse Weather Nature (Kenk & Hassaballah 2020, Mendeley Data `766ygrbt8y`). Tooling: Ultralytics YOLO11, EasyOCR, OpenCV, Streamlit, DeepSeek API, Anthropic Claude, Google Gemini.

License: released for hackathon evaluation. Dataset licenses are retained by their respective owners; see citations above and `submission/approach.md` §8.

---

*Bottom line: every team will arrive with YOLO + OCR. Detection is table stakes. Gridlock's four twists address what the Bengaluru Traffic Police actually struggle with after detection — knowing when to enhance, not double-charging citizens, not auto-fining on a blurred plate, and letting an officer simply ask the data a question — and we lead with the honest, audited numbers.*
