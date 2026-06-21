# Gridlock Hackathon 2.0 — Traffic Violation Detection System

## Context
- Flipkart × Bengaluru Traffic Police hackathon, Round 2 (Prototype Phase)
- **Deadline: June 21, 2026 11:59 PM UTC**
- Solo participant, building on RunPod (RTX A6000, 58GB RAM, 8 vCPU)
- Submission: 8-slide PPT + source code zip on HackerEarth
- Top 10 pitch live at Flipkart HQ to Bengaluru Traffic Police leadership

## Problem Statement
- Build a CV-based system to detect traffic violations from camera images
- Tasks: preprocessing, vehicle/rider detection, violation detection, license plate OCR, evidence generation, analytics
- Bengaluru already has a live ITMS with 250+ cameras catching 25k violations/day — our prototype must differentiate, not duplicate

## Our Four Differentiators
1. **Condition-adaptive preprocessing** — classify weather first (Clear/Haze/Rain), apply CLAHE only when needed. Prove via DAWN dataset benchmark: raw vs blanket vs adaptive
2. **Multi-source fusion with dedup** — same violation from CCTV + bodycam + citizen app → one record. Match on plate + time window ±60s + spatial proximity ±200m
3. **Confidence-tiered routing** — ≥0.90 auto-challan, 0.60-0.89 human review queue, <0.60 analytics only. Asymmetric thresholds per violation type
4. **LLM-powered analytics** — natural language query over violation DB via DeepSeek (dev) / Claude API (final)

## Tech Stack
- Python 3.10+
- ultralytics (YOLO11)
- roboflow (dataset download)
- easyocr (license plate OCR)
- opencv-python-headless (preprocessing)
- streamlit (dashboard UI)
- openai SDK (DeepSeek API — OpenAI-compatible)
- anthropic SDK (Claude API — final only)
- SQLite (violation database)
- matplotlib/seaborn (benchmark charts)

## Commands
- Install deps: `pip install -r requirements.txt`
- Run dashboard: `streamlit run src/dashboard/app.py --server.port 8501`
- Run YOLO training: `yolo detect train data=data/helmet_dataset/data.yaml model=yolo11n.pt epochs=30 imgsz=640 batch=16`
- Run DAWN benchmark: `python benchmarks/dawn_benchmark.py`
- Run full demo pipeline: `python demo/run_demo.py --image path/to/image.jpg`

## Project Structure
```
gridlock/
├── CLAUDE.md
├── requirements.txt
├── setup.sh
├── docs/                        # Research knowledge bases (read-only reference)
│   ├── knowledge_base.md
│   └── four_twists_scoping.md
├── data/                        # Datasets (downloaded by setup.sh)
├── models/                      # Trained model weights
├── src/
│   ├── preprocessing/           # Weather classifier + adaptive CLAHE
│   ├── detection/               # YOLO inference + plate OCR
│   ├── enforcement/             # Confidence routing + dedup + evidence packaging
│   ├── analytics/               # DB manager + LLM query layer
│   └── dashboard/               # Streamlit app
├── benchmarks/                  # DAWN benchmark scripts + results
├── demo/                        # End-to-end demo scripts
└── submission/                  # Final PPT + approach doc + zip
```

## Coding Style
- Single-responsibility functions, clear docstrings
- All file paths relative to project root `gridlock/`
- Use `pathlib.Path` not string concatenation for paths
- Print progress/status to stdout during long operations
- Handle errors gracefully with try/except — never crash silently
- Every module should be independently testable via `if __name__ == "__main__"` block

## Database Schema
- Table `violations`: id, plate_number, plate_confidence, violation_type, detection_confidence, overall_confidence, routing_tier, source_type, camera_id, latitude, longitude, intersection_name, timestamp, weather_condition, preprocessing_applied, evidence_image_path, merged_with, status, created_at
- Table `evidence`: id, violation_id, source_type, image_path, camera_id, timestamp, raw_image_path

## Key Decisions Already Made
- Use YOLO11n (5.7MB) as primary model — fast, edge-deployable
- Use EasyOCR for plates — free, local, handles Indian scripts
- Use DeepSeek API during development (OpenAI-compatible), swap to Claude API for final demo
- DAWN dataset (1,000 images) for preprocessing benchmark
- Roboflow helmet+plate dataset (20k images with pre-trained YOLOv11) as primary training data
- Streamlit for all UI — single app.py with tabs

## Important Constraints
- Do NOT spend time on: DeepSORT tracking, video processing, edge deployment, YOLO11x training — mention in slides only
- Do NOT train from scratch — fine-tune existing pre-trained models
- Focus on working demo over perfect accuracy
- The PPT matters as much as the code — judges evaluate pitch + prototype
