# Deploying Gridlock on Streamlit Community Cloud

This guide deploys the Gridlock dashboard (`src/dashboard/app.py`) to
[Streamlit Community Cloud](https://share.streamlit.io) — a free, **CPU-only**
host with roughly **1 GB of RAM**. The dashboard's three tabs are:

1. **Live Detection** — upload a frame and run the full pipeline (heavy: loads
   YOLO + EasyOCR; see the memory caveat below).
2. **Violation Log** — filterable, tier-colour-coded log over the pre-seeded
   SQLite database (lightweight).
3. **Analytics Chat** — natural-language questions answered via DeepSeek/Gemini
   (lightweight; just DB reads + an API call).

The **Violation Log + Analytics Chat tabs are the demo highlight** and run
comfortably on the free tier. Live Detection may exceed the memory budget — read
the **Memory caveat** section before relying on it in a live pitch.

---

## What's in the repo for deployment

| File | Purpose |
|------|---------|
| `requirements.txt` | Runtime Python deps (CPU torch comes via `ultralytics`). |
| `packages.txt` | apt packages Streamlit Cloud installs (`libgl1`, `libglib2.0-0`) for OpenCV/EasyOCR. |
| `.streamlit/config.toml` | Headless server + clean dark theme. |
| `.streamlit/secrets.toml.example` | Template for the keys you paste into the Cloud "Secrets" box. |
| `.env.example` | Template for **local** runs (`cp .env.example .env`). |
| Secrets bridge in `src/dashboard/app.py` | Copies `st.secrets` into `os.environ` so the existing `.env`-based code works on Cloud unchanged. |

---

## Step-by-step

### 1. Pre-seed the database (already committed)

The dashboard reads `data/violations.db`. The repo's `.gitignore` is already set
up to **track `data/violations.db`** (and `data/camera_configs/`, a few sample
images) while excluding the large datasets — so the seeded DB ships with the repo
and the deployed Violation Log + Analytics Chat tabs have data out of the box.

If you want to refresh it with new demo data before deploying:

```bash
python scripts/populate_demo_db.py   # re-seeds data/violations.db (all 7 types)
git add data/violations.db
git commit -m "Refresh seeded violation DB"
```

> The dashboard calls `init_db()` on boot, so even a missing DB won't crash — but
> the committed seeded DB is what gives judges data to explore. Evidence images
> (`data/evidence/`) are git-ignored to keep the repo lean; the Violation Log
> degrades gracefully (shows a placeholder) when an evidence image isn't present.

### 2. Push the repo to GitHub

```bash
git remote add origin https://github.com/<you>/gridlock.git   # if not already set
git push -u origin main
```

The repo must be on GitHub (public, or private with Streamlit granted access).

### 3. Create the app on Streamlit Community Cloud

1. Go to **https://share.streamlit.io** and sign in with GitHub.
2. Click **New app** -> **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository**: `<you>/gridlock`
   - **Branch**: `main`
   - **Main file path**: `src/dashboard/app.py`
4. Do **not** deploy yet — add secrets first (next step).

### 4. Add secrets

Click **Advanced settings… -> Secrets** (or, after creating the app,
**Manage app -> Settings -> Secrets**). Paste the contents of
`.streamlit/secrets.toml.example` **with your real values filled in**, e.g.:

```toml
GEMINI_API_KEY = "AI..."           # required for VLM violation types + Gemini analytics
GEMINI_MODEL = "gemini-2.5-flash"

DEEPSEEK_API_KEY = "sk-..."        # default NL->SQL analytics backend
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

# Recommended on the free tier — disables heavy live inference only:
GRIDLOCK_LITE = "1"
```

The secrets bridge at the top of `app.py` copies each of these into
`os.environ` (via `setdefault`) before the LLM/VLM clients are imported, so the
existing `python-dotenv`-based code finds them with **no code changes**. Never
commit real keys — `secrets.toml.example` is documentation only.

### 5. Deploy

Click **Deploy**. The first build installs the apt packages from `packages.txt`
and the Python deps from `requirements.txt` (a few minutes — `ultralytics`
pulls the CPU torch wheel). When the build finishes, the dashboard boots
headless and is served at your `*.streamlit.app` URL.

---

## Memory caveat (read this)

The free tier has ~1 GB RAM and no GPU. The **Live Detection** tab loads YOLO
twice (`detect_unioned`) plus EasyOCR, which can exceed that budget and get the
app OOM-killed. Two layers of protection are built in:

1. **`GRIDLOCK_LITE` flag (recommended on free tier).** Set `GRIDLOCK_LITE = "1"`
   in Secrets. The Live Detection tab then shows a friendly note and **skips**
   model loading entirely, while the Violation Log + Analytics Chat tabs stay
   fully live.
2. **Graceful inference guard.** Even with `GRIDLOCK_LITE` off, if model
   loading/inference fails (e.g. `MemoryError`), the tab shows a friendly
   message and the rest of the dashboard keeps working — it never crashes the
   whole app.

> Note: a hard OOM can have the OS `SIGKILL` the whole process, which no
> in-process `try/except` can catch. On the free tier, prefer `GRIDLOCK_LITE=1`
> and demo Live Detection from a local run (or a paid tier with more RAM).

### CPU-only is fine

No code changes are needed for CPU:

- **YOLO/torch** auto-select CPU when no CUDA device is present.
- **EasyOCR** tries `gpu=True`, catches the failure, and falls back to
  `gpu=False` (CPU) automatically.

This was verified by booting the app headless with `CUDA_VISIBLE_DEVICES=""`
(no GPU) — it serves HTTP 200 with no GPU in use.

---

## Local development (for comparison)

```bash
cp .env.example .env          # fill in your real keys
pip install -r requirements.txt
streamlit run src/dashboard/app.py --server.port 8501
```

Locally the secrets bridge is a no-op (no `secrets.toml`), so the app reads keys
from `.env` via `python-dotenv` exactly as before. A GPU, if present, is used
automatically; leave `GRIDLOCK_LITE` unset to enable full Live Detection.
