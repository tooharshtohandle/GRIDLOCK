# Gridlock Hackathon — Our Four Twists: Deep Research & Scoping
## Compiled: June 20, 2026

---

## TWIST 1: Condition-Adaptive Preprocessing
### "Know WHEN to enhance, not just HOW"

### What exists today

Every single traffic violation system found in the research — NAYAN AI, Techling AI, all the GitHub implementations, all the Roboflow projects — applies either NO preprocessing or BLANKET preprocessing. Nobody is detecting the weather condition first and then adapting.

The only system that does condition-adaptive preprocessing is **CADENet** (arXiv, 2025), and it's for autonomous driving, not traffic enforcement. CADENet uses a three-thread architecture: Thread S runs YOLOv11n at full speed with zero preprocessing (safety path), Thread Q runs condition-specific enhancement in parallel, and Thread E uses CLIP zero-shot to classify weather. The key insight: the safety-critical detection path is NEVER slowed down by preprocessing. Enhancement results are fused in via entropy-guided NMS only when they help.

### The research gap we exploit

Nobody in the traffic violation detection space is doing this. The Bengaluru ITMS system doesn't do it. NAYAN AI doesn't mention it. Every GitHub repo just runs YOLO on raw frames. But the research clearly shows blanket preprocessing HURTS:

- Blanket dehazing drops mAP by 14.7% (IIETA 2025)
- Deraining smooths edges and WORSENS detection vs raw rainy images (arXiv review)
- DCP fog removal dropped detections by 26.7% in one study
- The "From Fog to Failure" paper explicitly warns that dehazing degrades clear image detection

### How to build it (scoped for hackathon)

**Simplest viable version (recommended):**
1. A lightweight weather/visibility classifier using brightness histogram + contrast ratio + edge density — no need for CLIP or a separate CNN
2. Three categories: Clear, Low-light/Haze, Rain/Wet
3. For Clear: no preprocessing, pass straight to YOLO
4. For Low-light/Haze: apply CLAHE (clip=2.0, tile=8×8 on LAB L-channel) — parameters you already know from medicine project
5. For Rain/Wet: apply light CLAHE (clip=1.5) + bilateral smoothing — from CADENet's approach

**Proof mechanism:**
- Take DAWN dataset (1,000 images, 4 weather conditions)
- Run stock YOLO → get per-condition mAP
- Run YOLO + blanket CLAHE on ALL images → show it helps degraded but hurts clear
- Run YOLO + your adaptive pipeline → show it helps degraded AND doesn't hurt clear
- Present the 3-way comparison table

**What makes this a twist:** You're not just saying "we preprocess images." You're saying "we proved that blind preprocessing hurts, so we built a system that knows when to intervene." That's a more sophisticated and honest story than anyone else will tell.

### Key references to cite
- IIETA 2025: Weather-adaptive dehazing tradeoffs on DAWN
- CADENet 2025: Condition-adaptive architecture 
- "From Fog to Failure" 2025: Dehazing hurts clear images
- WeatherEye (Cerema): Traffic camera weather classification with DCNNs
- MLKD 2024: 97.3% weather classification accuracy on DAWN with lightweight student model
- Nature 2025: Real-time road scene classification + enhancement for driver assistance

---

## TWIST 2: Multi-Source Fusion with Deduplication
### "One violation, one record, regardless of how many cameras caught it"

### What exists today

This is the biggest gap. Bengaluru has three parallel evidence systems:
1. **ITMS fixed cameras** (250+ ANPR, 80 red-light cameras) → centralized server
2. **Body-worn cameras** on officers → separate system
3. **Public Eye citizen app** → separate mobile uploads

NAYAN AI (the closest Indian competitor) handles CCTV feeds and dashcam feeds separately. Their CCTV module processes fixed cameras. Their dashcam module processes mobile feeds. But there's NO mention of cross-source deduplication. Each module generates its own violation records independently.

**The only system found that addresses deduplication is:**
- **Edge-AI Perception Node (arXiv 2026):** Uses a 3-5 second deduplication window per node with rate-limiting (max 10Hz per node) to prevent "alert storms." But this is SINGLE-camera dedup (preventing the same YOLO detection from being logged 30 times). It's NOT cross-camera or cross-source dedup.
- **Genetec Security Center:** Has an "Identical plate multi-vehicle report" that flags the same plate at two distant locations within a short time — but this is for detecting CLONED plates, not deduplicating violations.
- **EPSTEM 2024 paper:** "Significant Improvement in License Plate Recognition through Image Deduplication" — uses perceptual hashing + locality-sensitive hashing (LSH) to detect duplicate IMAGES, then OCR to verify. This is the closest technical approach but applied to storage optimization, not violation deduplication.
- **Multi-camera vehicle tracking (arXiv):** Uses spatiotemporal constraints + appearance matching for cross-camera tracking. Could be adapted for dedup.

### The research gap we exploit

Nobody has built a system that says: "Camera 47 at MG Road junction caught a helmetless rider on plate KA-01-XX-1234 at 08:42:17. A citizen uploaded a photo via Public Eye showing the same plate, same location, at 08:42:23. These are the same violation — merge into one record with evidence from both sources."

This is a real problem the Bengaluru Traffic Police faces daily. If the same violation generates two challans, the citizen disputes it and public trust erodes.

### How to build it (scoped for hackathon)

**Core matching logic:**
```
For each new violation record:
  1. Extract: plate_number, timestamp, GPS/camera_location, violation_type
  2. Query existing records within:
     - Time window: ±60 seconds
     - Spatial window: ±200 meters (or same intersection)
     - Same plate number (fuzzy match for OCR errors)
     - Same or compatible violation type
  3. If match found: MERGE records, link evidence from both sources
  4. If no match: CREATE new violation record
```

**Data model:**
```
Violation {
  id, merged_from[], 
  plate_number, plate_confidence,
  timestamp_first, timestamp_last,
  location_lat, location_lon, intersection_name,
  violation_type, confidence_score,
  evidence_sources: [{source_type: "CCTV"|"bodycam"|"citizen_app", 
                       image_url, camera_id, timestamp}],
  status: "auto_confirmed"|"pending_review"|"disputed"
}
```

**What makes this a twist:** You're solving a coordination problem that nobody else addresses. Every other team will build "detect violation → generate challan." You build "detect violation → check if this violation already exists from another source → merge or create." The judges (Bengaluru Traffic Police) will immediately recognize this as a real operational pain point.

### Key references to cite
- Edge-AI Perception Node 2026: Single-camera dedup with 3-5s windows
- EPSTEM 2024: Perceptual hashing + LSH for image deduplication
- Multi-camera vehicle tracking (arXiv): Spatiotemporal cross-camera matching
- Cloned vehicle detection framework: Plate-based spatiotemporal anomaly detection
- NAYAN AI architecture: Shows the multi-source problem (CCTV + dashcam + citizen) but doesn't solve cross-source dedup

---

## TWIST 3: Confidence-Based Human-in-the-Loop Routing
### "Auto-challan the obvious, queue the ambiguous"

### What exists today

**Every single implementation found uses a flat confidence threshold:**
- kumarvishal01971's system: confidence 0.5 across all models
- Automated AI-Driven system (IJSRET 2026): threshold at 0.3 for plates
- NAYAN AI: "Supervisors can review, verify, and auto-export verified events"
- Techling AI: "human-in-loop review process" mentioned but not detailed
- All GitHub repos: single threshold, binary decision (violation/not)

**Nobody implements tiered routing.** The research on confidence thresholds (LlamaIndex article, Conifers AI glossary) clearly describes the pattern:
- High confidence (>85%): Auto-process
- Medium confidence (60-84%): Queue for review
- Low confidence (<60%): Log for analytics only

**The US patent (US8760317)** for HOV lane enforcement is the closest: it uses historical violation data to ADJUST confidence thresholds per vehicle over time. Repeat offenders get lower thresholds (easier to flag), previously-dismissed vehicles get higher thresholds. But this is for highway lane violations, not the full traffic violation spectrum.

**The Automated Enforcement Chain article** explicitly discusses the "autoratio" concept used in France and Netherlands: 90%+ of license plates must be read and processed automatically, with less than 1 in 10,000 read erroneously. This provides real-world benchmarks for what "acceptable auto-challan confidence" looks like.

### The research gap we exploit

Current systems either auto-flag everything above threshold (high false positive rate → angry citizens) or require human review of everything (defeats the purpose of automation). Nobody combines asymmetric thresholds (stricter for actions that cost citizens money) with intelligent queue routing.

### How to build it (scoped for hackathon)

**Three-tier routing:**
```
Tier 1 - AUTO-CHALLAN (confidence ≥ 0.90):
  - Detection confidence high
  - License plate OCR confidence high  
  - Clear evidence image
  → Auto-generate challan, no human review needed

Tier 2 - HUMAN REVIEW QUEUE (confidence 0.60-0.89):
  - Detection confident but plate unclear, OR
  - Plate clear but violation classification ambiguous
  → Route to officer review dashboard with:
    - Cropped violation image
    - Confidence breakdown (detection: X%, plate: Y%, violation type: Z%)
    - Reason for review ("low plate confidence" / "ambiguous helmet status")
    - One-click approve/reject

Tier 3 - ANALYTICS ONLY (confidence < 0.60):
  - Too uncertain for enforcement action
  - But logged for: hotspot analysis, pattern detection, model retraining
  → Feeds into violation heatmap and trend dashboard
```

**The asymmetric threshold insight:**
False positive cost is NOT symmetric across violation types:
- Helmet violation false positive → ₹1,000 wrongful fine + citizen anger + legal challenge
- Wrong-side driving false positive → same monetary cost BUT also a safety accusation
- Triple riding false positive → citizen has to prove they weren't triple riding

So the threshold for auto-challan should be STRICTER for violations with higher dispute cost. This is a design philosophy, not just a technical threshold — and it shows the judges you've thought about real-world deployment consequences.

### Key references to cite
- LlamaIndex article on confidence thresholds: "Can't optimize for everything at once — pick two, the third will suffer"
- Automated Enforcement Chain: 90% autoratio standard, <1/10,000 error rate
- US Patent 8760317: Historical confidence adjustment per vehicle
- RoadEye (ACM 2025): False positive removal at 0.3 threshold tradeoff
- NAYAN AI: "supervisors can review and verify" — but no tiered routing described
- Techling AI: "human-in-loop review process" — most similar but lacks confidence-tier detail

---

## TWIST 4: Claude-Powered Analytics & Natural Language Query Layer
### "Ask the system, don't just look at dashboards"

### What exists today

**Every traffic violation system has a basic dashboard:**
- NAYAN AI: "live alert dashboards, violation-heatmaps and trend-analytics"
- Techling AI: Kafka → GPU workers → Streamlit dashboard
- kumarvishal01971: SQLite + Streamlit analytics dashboard
- MThabsheer7: React + Recharts dashboard
- Edge-AI Perception Node: "spatiotemporal heat maps, peak-hour profiling, and policy analytics"

**None of them have a natural language query interface.** Every dashboard requires the user to know which filters to click, which date range to select, which violation type to choose from a dropdown. An officer who wants to know "Which intersection had the most helmet violations during morning rush hour last month?" has to manually navigate through filters.

**In law enforcement specifically:**
- **Policing Insight article (2025):** "We are moving toward a future where every patrol officer has the equivalent of an expert intelligence analyst at their side, able to instantly access and analyse the full scope of available intelligence through natural conversation."
- **GraphAware Maestro:** LLM + knowledge graph for law enforcement, enabling natural language queries over criminal databases. Exactly the pattern, but for crime, not traffic violations.
- **National Policing Institute:** LLMs for report generation, data analysis, pattern identification. Describes the vision but not traffic-specific implementation.
- **Officer.com article (2025):** LLMs enabling investigators to "query large, complex data sets, such as knowledge graphs, spreadsheets, or case files, using plain language."
- **arXiv paper on LLM text-to-query:** Shows a law enforcement agent querying a suspect database with natural language, which gets converted to graph database queries.
- **TransGPT:** A traffic-specific LLM that can predict traffic situations and handle accident reporting.
- **AccidentGPT:** Multi-modal LLM for accident analysis from V2X data.

### The research gap we exploit

The law enforcement world is actively exploring LLM-powered intelligence interfaces, but NOBODY has built one specifically for traffic violation analytics. The traffic enforcement world is stuck on fixed dashboards. The law enforcement intelligence world is moving to LLM interfaces. We bridge the two.

### How to build it (scoped for hackathon)

**Architecture:**
```
Violation Database (SQLite/PostgreSQL)
        ↓
Claude API (Anthropic) — via Student Builder program access
        ↓
Natural Language Interface (Streamlit chat component)
```

**Example queries and how they translate:**
```
Officer: "Which area had the most violations last week?"
→ Claude generates: SELECT intersection, COUNT(*) FROM violations 
  WHERE timestamp > datetime('now', '-7 days') 
  GROUP BY intersection ORDER BY COUNT(*) DESC LIMIT 5

Officer: "Compare helmet violations between MG Road and Brigade Road 
         during peak hours"
→ Claude generates appropriate query + formats comparison table

Officer: "Generate a report on triple riding trends for the last month"
→ Claude queries data + generates structured summary with trends, 
  peak times, hotspots, recommendations

Officer: "Are we seeing more violations during rainy weather?"
→ Claude correlates violation counts with weather metadata
```

**What you actually build:**
1. A Streamlit chat interface
2. Claude API call that receives: user query + database schema + last 5 conversation turns
3. Claude generates SQL, executes it, then summarizes results in natural language
4. Optional: Claude generates a matplotlib chart alongside the text response

**What makes this a twist:** This is the one feature nobody else in the hackathon will have. Every team will have some YOLO-based detection pipeline. Nobody else will have an LLM-powered interface where the officer asks a question in plain English/Hindi and gets an analytics response. It's also the most demo-friendly feature — you can live-type a query and get an answer in front of the judges.

### Key references to cite
- Policing Insight 2025: "Expert intelligence analyst at their side through natural conversation"
- GraphAware Maestro: LLM + knowledge graph for law enforcement
- LLM Maturity Model for text-to-query: Law enforcement agent querying suspect database
- TransGPT / AccidentGPT: Traffic-specific LLM applications
- Officer.com 2025: LLMs for querying complex law enforcement data in plain language
- Anthropic Student Builder Program: Your technical + financial access

---

## COMPETITIVE LANDSCAPE SUMMARY

| Feature | NAYAN AI | Techling AI | GitHub Repos | Our Prototype |
|---|---|---|---|---|
| Basic violation detection | ✅ 10+ types | ✅ 4 types | ✅ 2-4 types | ✅ 3-4 types |
| License plate OCR | ✅ Multi-lingual | ✅ EasyOCR/PaddleOCR | ✅ Various | ✅ EasyOCR + Azure |
| Evidence packaging | ✅ Video + metadata | ✅ Image + metadata | ⚠️ Basic | ✅ Full |
| Dashboard | ✅ Enterprise | ✅ Streamlit | ✅ Streamlit/React | ✅ Streamlit |
| **Condition-adaptive preprocessing** | ❌ | ❌ | ❌ | ✅ **Unique** |
| **Multi-source dedup** | ❌ | ❌ | ❌ | ✅ **Unique** |
| **Confidence-tiered routing** | ⚠️ Manual review | ⚠️ Human-in-loop mentioned | ❌ | ✅ **Structured tiers** |
| **LLM natural language query** | ❌ | ❌ | ❌ | ✅ **Unique** |
| Edge deployment | ✅ On-premise option | ❌ | ✅ MThabsheer7 | ✅ Architecture shown |
| DeepSORT tracking | ❌ mentioned | ❌ | ⚠️ Some repos | ✅ Architecture shown |

### Bottom line: 
Detection is a commodity. Every team will have YOLO + OCR. Our four twists address what happens AFTER detection — which is where the actual enforcement system lives and where Bengaluru's real operational gaps are.

---

*Research compiled from 90+ sources across web search and Exa. Ready to finalize scope and start building.*
