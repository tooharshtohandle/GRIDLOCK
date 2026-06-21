# Gridlock Hackathon 2.0 — Round 2 Research Knowledge Base
## Problem 3: CV-Based Traffic Violation Detection
### Compiled: June 20, 2026

---

## 1. DATASETS — Ready to Use

### Helmet + Rider Detection (Primary Need)

| Dataset | Source | Size | Classes | Format | Notes |
|---|---|---|---|---|---|
| Indian Helmet Detection | Kaggle (aryanvaid13) | — | helmet/no-helmet | — | Indian-specific traffic scenes |
| Helmet & Number Plate Detection for Motorbike Safety | Roboflow (HELMET AND NUMBER PLATE DETECTION PROJECT) | 20,000 images | Helmet, No Helmet, Number Plate, Bike | YOLOv11 | **Best option** — massive, pre-trained YOLOv11 model available, 300 epochs |
| Helmet Detection Using YOLO v8 | Roboflow (annotate-qnmlb) | 214 images | withHelmet, withoutHelmet | YOLOv8 | Small but cleanly labeled |
| Motorcycle Helmet | Roboflow (traffic-analysis) | 1,300 images | helmet, no_helmet | YOLO | Good size, clean binary labels |
| Helmet Detection Project | Roboflow (NCKH 2023) | — | helmet, license_plate, motorcyclist | YOLOv8s/n/m | Multiple pre-trained models available |
| CADSIT (Culturally-Adaptive) | GitHub (Rithwik-7274) | Custom | Helmet, Pagdi (Turban), No-Helmet | YOLOv11m, RT-DETR | **Indian-specific** — handles turbans, dupattas, burqas. DeepSORT tracking discussed. |

### License Plate Detection (for OCR pipeline)

| Dataset | Source | Size | Format | Notes |
|---|---|---|---|---|
| Indian Number Plate | Roboflow (ANPR) | — | YOLO | Indian plates specifically |
| Indian Number Plates | Roboflow (DataCluster Labs) | — | COCO, YOLO, Pascal VOC, TF-Record | Commercially curated, Indian-specific |
| Indian Car Bike Number Plate | Roboflow (IndianNumberPlatesDetection) | — | YOLO | Cars AND bikes, Jan 2026, fresh |
| Indian License Plate Detection | Roboflow (license-plate-detection-khhkb) | — | YOLO | Jun 2024 |
| License Plate Detection | Kaggle (barkataliarbab) | 10,125 images | YOLO v5–v11, COCO | Large, varied lighting/weather, 70/20/10 split |
| Indian License Plates with Labels | Kaggle (kedarsai) | 2,181 images | YOLOv5 | Manually labeled + model-expanded |
| License Plate Recognition | Roboflow (Universe Projects) | — | YOLO | Used in multiple GitHub implementations |

### Triple Riding Detection

| Dataset | Source | Notes |
|---|---|---|
| triple-rider-detection | GitHub (kashishparmar02) | 6,000+ images, YOLOv8, detects >2 riders + helmet + mobile usage |
| TR-TRVD Dataset | ResearchGate | 3 classes: Helmet, Non-Helmet, Bike with rider. Custom + public combined |
| Springer 2025 paper dataset | link.springer.com | DetectNet_v2 + YOLOv8, 1,715 custom images from Indian intersections |

### Adverse Weather / Degradation Benchmarks

| Dataset | Source | Size | Conditions | Notes |
|---|---|---|---|---|
| DAWN | IEEE DataPort / arXiv | 1,000 images | Fog, snow, rain, sandstorm | **Standard benchmark** — annotated bounding boxes, real traffic scenes |
| RTTS (RESIDE) | — | 4,322 images | Real-world haze | Object detection annotations included |
| FoggyCityscapes | — | Synthetic | Fog at multiple visibility levels | Generated from Cityscapes using atmospheric scattering model |
| VOC-Fog | arXiv (FriendNet) | Synthetic | Fog | Generated from VOC using atmospheric scattering model |
| ExDark | — | — | Low-light / extreme dark | Used for low-light enhancement benchmarks |

### Indian Driving Context

| Dataset | Source | Size | Notes |
|---|---|---|---|
| IDD (India Driving Dataset) | idd.insaan.iiit.ac.in (IIIT Hyderabad) | 10,000 images, 34 classes | Front-facing camera from Hyderabad + Bangalore drives. Unstructured roads, auto-rickshaws, animals, etc. |
| IDD-3D | idd3d.github.io | 12,000 LiDAR frames | Multi-modal (camera + LiDAR), 223k annotated 3D objects, 17 categories |

---

## 2. PROVEN ARCHITECTURES & PIPELINES

### Two-Stage Detection Pipeline (Most Common in Literature)

**Stage 1: Vehicle/Rider Detection**
- DetectNet_v2 (NVIDIA TAO) with ResNet18 backbone — used in the Frontiers 2025 paper achieving 98.56% helmet detection
- YOLOv8/v11 for motorcycle localization

**Stage 2: Violation Classification**
- YOLOv8 fine-tuned for per-violation heads (helmet/no-helmet, license plate)
- Separate classifier heads per violation type

**Stage 3: License Plate OCR**
- EasyOCR — plug-and-play, 80+ languages, handles Indian scripts
- PaddleOCR — more accurate than EasyOCR in benchmarks, resource-efficient
- Pipeline: YOLO detects plate → crop → grayscale → normalize → scale to 300 DPI → OCR → regex validate Indian format (XX-00-XX-0000)

**Key Published Results:**
- Frontiers 2025 (Indian smart city): 98.56% helmet detection, 97.6% plate detection
- YOLOv11 + EasyOCR (Indian plates): 92.4% mAP plate detection, 88.2% character recognition, 43ms/frame
- YOLOv5s (triple riding): 97.8% mAP daylight, 95.1% nighttime

### Complete Open-Source Implementations (GitHub)

| Repo | Stack | Features | Stars/Activity |
|---|---|---|---|
| JimmyNguyen09-AI/Traffic-Light-Violation-Detection-YOLO | YOLOv8 + ByteTrack + Streamlit | Red light violation, stop-line crossing, HSV traffic light detection, license plate, Docker | Active 2026 |
| kumarvishal01971/Traffic_violation_detection | 4 Roboflow models + Tesseract | No helmet, triple riding, red light, license plate, SQLite DB, analytics dashboard | Active 2025 |
| MThabsheer7/traffic-violation-system | YOLO26n + OpenVINO INT8 + React | **Edge-first architecture**, wrong way, illegal parking, FastAPI + WebSocket, Docker | Active Feb 2026 |
| coding-brigade/advanced-anpr-fr | YOLOv8 + FRS | ANPR + Facial Recognition, automated e-challan, Indian law enforcement focus | Active 2025 |
| ThanhSan97/Helmet-Violation-Detection-Using-YOLO-and-VGG16 | YOLOv8 + VGG16 + PyQt5 | 3-model pipeline (motorcycle → rider → helmet), GUI interface | — |
| rahatzamancse/Traffic-Rules-Violation-Detection | OpenCV + TensorFlow | Signal, parking, direction violations, GUI, database logging | Classic reference |
| HassanRasheed91/Red-Light-Violation-Detection | YOLOv12 + ByteTrack | CLAHE on V channel, morphological ops, HSV masking, brightness-weighted voting | Latest YOLO version |

---

## 3. PREPROCESSING FOR DEGRADED CONDITIONS — The Research

### What Works (with Evidence)

**CLAHE (Contrast Limited Adaptive Histogram Equalization)**
- Applied to L channel in LAB color space: clip=2.0, tile=8×8
- IIETA 2025 paper: CLAHE-based enhancement for rain, sand, snow on DAWN dataset — recall +12.3%, precision +7.1%
- Springer 2026 systematic review: "CLAHE and Zero-DCE are more successful in improving detection consistency" on ExDark with YOLOv8-v11
- CADENet 2025: CLAHE with clip=2.0 on LAB L channel achieved ΔF1=+0.023 on snow, no training cost
- Your own work: already tuned clipLimit=2.0, tileGridSize=(8,8) on medicine strip images

**Dark Channel Prior (DCP) — for fog specifically**
- Standard defogging technique, used in CADENet, IDOD-YOLOV7, rapid fog-removal strategies
- Caveat from IIETA paper: DCP processing can remove genuine objects along with scattering — fog detections DROPPED by 26.7% in one study
- Best for dense fog but needs careful tuning

**Gamma-Based Color Correction — for rain**
- Used alongside CLAHE in the IIETA weather-adaptive pipeline
- Rain uses higher clip limit to avoid over-brightening

**Image-Adaptive YOLO (IA-YOLO)**
- Differentiable image processing (DIP) module with parameters predicted by small CNN
- End-to-end training: enhancement module learns to improve images for detection in weakly supervised manner
- Source code available: github.com/wenyyu/Image-Adaptive-YOLO
- Works for both foggy AND low-light

### Critical Warnings from Research

1. **Dehazing can HURT clear image detection** — "From Fog to Failure" (arXiv 2025) shows dehazing unexpectedly degrades performance on clear images. Solution: selective preprocessing, not blanket enhancement.

2. **Deraining often degrades detection** — arXiv review shows deraining algorithms smooth edges and destroy features, performing WORSE than directly using rainy images. Synthetic rain ≠ real rain.

3. **The fundamental tradeoff** — IIETA paper: "Weather-adaptive dehazing reveals a fundamental trade-off between detection completeness and localization accuracy. Recall increases 12.3%, precision rises 7.1%, yet mAP drops 14.7%."

4. **Object-type dependency** — Motorcycle benefits (+3.3 AP), bicycle collapses (-49.4 AP), car stays robust. Thin structures fail under edge artifacts; dense objects gain from enhanced visibility.

5. **Recommendation from literature**: Apply dehazing for small dense objects in snow/sand. Avoid for thin structures or fog where classical methods introduce harmful artifacts. Use condition-adaptive approaches, not blanket preprocessing.

### Synthetic Degradation Methods (for your benchmark)

Standard approach used in multiple papers:
```
# Atmospheric Scattering Model for fog
I(x) = J(x) * t(x) + A * (1 - t(x))
# where J(x) is clear image, t(x) is transmission map, A is atmospheric light

# For rain: add synthetic rain streaks using OpenCV
# For low-light: gamma correction to darken
# For blur: Gaussian/motion blur kernels

# OpenCV implementations readily available
```

FoggyCityscapes, VOC-Fog, and Multifog KITTI all use this atmospheric scattering model approach.

---

## 4. YOUR EXISTING ASSETS — Mapped to Tasks

| Problem Statement Task | Your Existing Asset | Effort to Adapt |
|---|---|---|
| Image Preprocessing (rain, fog, low light) | SIFT/KAZE pipeline: CLAHE, histogram eq, Gaussian blur, orientation correction — parameters already tuned | Low — swap medicine images for traffic images |
| Vehicle/Rider Detection | YOLO11n (5.7MB) and YOLO11x (119MB) training workflow in Roboflow | Medium — retrain on traffic datasets |
| Helmet/Violation Detection | Roboflow augmentation workflow (proven mAP 25→46.6 with augmentation) | Medium — use pre-annotated helmet datasets |
| License Plate Recognition | Azure OCR pipeline (Aniket's code) with retry logic, error handling | Low — add Indian plate regex validation |
| Violation Classification + Confidence | Medicine comparison architecture: OCR → embedding similarity → LLM → combined decision | Medium — adapt decision logic for violations |
| Evidence Generation | Bounding box visualization already in weapon project | Low — annotate and save flagged frames |
| Analytics and Reporting | LLM integration pattern (GPT-4o-mini) + Anthropic Student Builder access | Medium — build Claude-powered query interface |
| Edge vs Centralized | YOLO11n vs YOLO11x benchmark data already available | Low — cite in pitch deck |

---

## 5. KEY REFERENCE PAPERS

| Paper | Year | Key Contribution | Relevance |
|---|---|---|---|
| Frontiers: CV-based rider helmet violation (Indian smart city) | 2025 | DetectNet + YOLOv8, 98.56% helmet accuracy, 1,715 custom images | Direct architecture reference |
| IIETA: Weather-Adaptive Dehazing on YOLOv9 | 2025 | CLAHE for rain/sand/snow, DCP for fog on DAWN dataset, quantified tradeoffs | Core evidence for preprocessing angle |
| "From Fog to Failure" (arXiv) | 2025 | Dehazing hurts clear images, selective preprocessing needed | Critical caveat for our approach |
| IDOD-YOLOV7 | 2023 | Joint defogging + detection, FTOD dataset | Architecture reference |
| IA-YOLO (Image-Adaptive) | 2021 | Differentiable preprocessing learned end-to-end | Elegant approach, code available |
| Springer: Triple riding detection in South Asia | 2025 | DetectNet_v2 + YOLOv8 two-stage, custom CCTV dataset | Triple riding methodology |
| DAWN Dataset paper | 2020 | 1,000 real adverse weather images, standard benchmark | Benchmark dataset for our proof |
| IDD (India Driving Dataset) | IIIT Hyderabad | 10,000 images, 34 classes, Hyderabad + Bangalore | Indian road context |
| CADENet (arXiv) | 2025 | Training-free, condition-adaptive, CLIP weather classification | Advanced preprocessing reference |
| Systematic review: Low-light + YOLO | 2026 | CLAHE and Zero-DCE best for YOLOv8-v11 detection consistency | Evidence for CLAHE choice |
| CADSIT (GitHub) | 2026 | Culturally-adaptive for Indian traffic — turbans, dupattas | Unique Indian consideration |

---

## 6. TECHNICAL BENCHMARKS TO CITE

| Metric | Value | Source | Context |
|---|---|---|---|
| Helmet detection accuracy | 98.56% | Frontiers 2025 | DetectNet + YOLOv8, Indian traffic |
| Number plate detection | 97.6% | Frontiers 2025 | Same system |
| Helmet detection (IDD dataset) | 95.2% | ScienceDirect 2024 | YOLO darknet + India Driving Dataset |
| YOLOv11 + EasyOCR plate mAP | 92.4% | IJCA 2025 | Indian license plates |
| OCR character recognition | 88.2% | IJCA 2025 | EasyOCR on Indian plates |
| Inference speed | 43ms/frame | IJCA 2025 | Real-time capable |
| Triple riding mAP (daylight) | 97.8% | Semantic Scholar | YOLOv5s |
| Triple riding mAP (nighttime) | 95.1% | Semantic Scholar | Same system, nighttime |
| DAWN baseline mAP@0.5 | 69.4% | IIETA 2025 | YOLOv9-C, all weather |
| CLAHE recall improvement | +12.3% | IIETA 2025 | Weather-adaptive on DAWN |
| Fog detection drop (DCP) | -26.7% | IIETA 2025 | Caution: DCP can hurt |
| Dehazing mAP drop | -14.7% | IIETA 2025 | Tradeoff: recall up but localization down |
| CLAHE on snow ΔF1 | +0.023 | CADENet 2025 | Training-free, clip=2.0 |
| Your augmentation mAP gain | 25→46.6 | Your weapon project | Proves augmentation value |

---

## 7. STRATEGIC IMPLICATIONS FOR THE PROTOTYPE

### What the research confirms about our planned approach:

1. **CLAHE is the safest preprocessing choice** — multiple papers confirm it improves detection consistency across YOLO versions. You already know how to tune it. DCP for fog is riskier (can remove real objects).

2. **Condition-adaptive preprocessing > blanket preprocessing** — The research strongly suggests detecting weather condition FIRST, then applying the appropriate enhancement. CADENet uses CLIP zero-shot for this. A simpler version: classify image brightness/contrast and apply CLAHE only when needed.

3. **The synthetic degradation benchmark is standard practice** — FoggyCityscapes, VOC-Fog, Multifog KITTI all use atmospheric scattering model. Your plan to degrade images and show mAP recovery is exactly what papers do.

4. **Two-stage pipeline is the proven architecture** — Detect vehicle/rider first (YOLO), then classify violation on cropped region. Not one model for everything.

5. **EasyOCR or PaddleOCR for Indian plates, not Tesseract** — PaddleOCR slightly more accurate, EasyOCR easier to integrate. Both massively outperform Tesseract on plates.

6. **DeepSORT tracking matters** — YOLO is memoryless; without tracking, the same violator gets flagged 30 times per second. CADSIT project explicitly identified this. Essential for real-world credibility.

7. **The 20,000-image Roboflow helmet dataset with pre-trained YOLOv11 is the fastest path** — 300 epochs already trained, 4 classes (Helmet, No Helmet, Number Plate, Bike). You could literally download and fine-tune.

8. **Edge-first architecture is a genuine differentiator** — MThabsheer7's traffic-violation-system (Feb 2026) uses YOLO26n + OpenVINO INT8, transmitting only JSON alerts. Matches your YOLO11n edge story perfectly.

---

*Knowledge base generated from 60+ sources across web search and Exa. Ready for prototype scoping.*
