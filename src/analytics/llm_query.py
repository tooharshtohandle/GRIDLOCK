"""
llm_query.py — Natural-language analytics layer for the Gridlock violation DB.

Pipeline
--------
1. Take a plain-English question from the user (e.g. "how many violations today?").
2. Ask an LLM to translate it into ONE read-only SQLite SELECT over the
   `violations` table, grounding the prompt with the real schema, table
   descriptions and a few genuine sample rows pulled from the DB.
3. Robustly extract the SQL (stripping markdown fences), guard against any
   non-SELECT / destructive statement, then run it via db_manager.execute_raw.
4. Feed the rows back to the LLM for a concise natural-language summary.

Two back-ends are supported with an identical flow:
  - DeepSeek  (default; OpenAI-compatible SDK; reasoning model deepseek-v4-pro)
  - Claude    (anthropic SDK; claude-sonnet-4-6; used for the final demo)

A module-level USE_CLAUDE flag plus the query_nl() dispatcher pick the back-end:
Claude is used only when USE_CLAUDE is True AND a non-empty ANTHROPIC_API_KEY is
present, otherwise DeepSeek. Every public function is defensive: API errors,
invalid SQL and empty results are all turned into a helpful natural_response and
never raised to the caller.

Runnable both as `python src/analytics/llm_query.py` and
`python -m src.analytics.llm_query`.
"""

import sys
import pathlib

# Make the project root importable so sibling `src.*` imports resolve whether the
# file is run directly or as a module. This file lives at src/analytics/, depth 2.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import os
import re
import json
from pathlib import Path

from dotenv import load_dotenv

from src.analytics.db_manager import (
    init_db,
    execute_raw,
    query_violations,
    get_stats,
    insert_sample_violations,
)

# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(str(ENV_PATH))

# Back-end selection. Flip USE_CLAUDE to True for the final live demo once a
# real ANTHROPIC_API_KEY is in .env; the dispatcher still falls back to DeepSeek
# if the key is missing/empty so dev never breaks.
USE_CLAUDE = False

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = "claude-sonnet-4-6"

# Reasoning models need generous headroom; SQL gen and summaries both use this.
# deepseek-v4-pro spends tokens on hidden reasoning before emitting content, so
# the summary budget is kept high to avoid an empty completion on bigger results.
SQL_MAX_TOKENS = 900
SUMMARY_MAX_TOKENS = 1200

# Words that immediately disqualify a generated statement as destructive.
_FORBIDDEN_SQL = (
    "drop", "delete", "update", "insert", "alter", "create",
    "replace", "truncate", "attach", "detach", "pragma", "vacuum", "reindex",
)

# --------------------------------------------------------------------------- #
# Real schema columns (the ONLY identifiers a generated query may reference).  #
# Kept in lock-step with _SCHEMA_DDL below and db_manager's CREATE TABLEs.     #
# Used by the column-grounding guard to reject SQL that invents columns the    #
# schema does not have (driver name, vehicle colour, …) instead of running it. #
# --------------------------------------------------------------------------- #
_VIOLATIONS_COLUMNS = {
    "id", "plate_number", "plate_confidence", "violation_type",
    "detection_confidence", "overall_confidence", "routing_tier", "source_type",
    "camera_id", "latitude", "longitude", "intersection_name", "timestamp",
    "weather_condition", "preprocessing_applied", "evidence_image_path",
    "merged_with", "status", "created_at",
}
_EVIDENCE_COLUMNS = {
    "id", "violation_id", "source_type", "image_path", "camera_id",
    "timestamp", "raw_image_path",
}
_REAL_COLUMNS = _VIOLATIONS_COLUMNS | _EVIDENCE_COLUMNS
_TABLE_NAMES = {"violations", "evidence"}

# SQLite keywords + built-in function names that may appear as bare identifiers
# in a generated SELECT. Anything that is NOT one of these, NOT a real column,
# NOT a declared alias and NOT a table/alias name is treated as a hallucinated
# column and the query is rejected gracefully.
_SQL_KEYWORDS = {
    "select", "from", "where", "group", "by", "order", "having", "limit",
    "offset", "join", "inner", "left", "right", "outer", "cross", "on", "using",
    "and", "or", "not", "in", "is", "null", "like", "glob", "between", "as",
    "distinct", "all", "union", "intersect", "except", "asc", "desc", "case",
    "when", "then", "else", "end", "with", "exists", "collate", "nocase",
    "escape", "cast", "true", "false",
}
_SQL_FUNCTIONS = {
    "count", "sum", "avg", "min", "max", "total", "round", "abs", "length",
    "lower", "upper", "trim", "ltrim", "rtrim", "substr", "substring", "replace",
    "coalesce", "ifnull", "nullif", "date", "time", "datetime", "julianday",
    "strftime", "now", "localtime", "unixepoch", "typeof", "instr", "printf",
    "group_concat", "iif", "integer", "real", "text", "numeric", "blob",
}

# Human-readable description of the schema for the system prompt. Kept in sync
# with db_manager's CREATE TABLE statements.
_SCHEMA_DDL = """\
TABLE violations (
    id                    INTEGER PRIMARY KEY,
    plate_number          TEXT,    -- e.g. 'KA 01 AB 1234'
    plate_confidence      REAL,    -- OCR confidence 0..1
    violation_type        TEXT,    -- one of: 'helmet','triple_riding','seatbelt','wrong_side_driving','illegal_parking','red_light','stop_line'
    detection_confidence  REAL,    -- YOLO confidence 0..1
    overall_confidence    REAL,    -- fused confidence 0..1
    routing_tier          TEXT,    -- 'auto_challan', 'human_review', 'analytics_only'
    source_type           TEXT,    -- 'cctv', 'bodycam', 'citizen_app'
    camera_id             TEXT,    -- e.g. 'CAM_07'
    latitude              REAL,
    longitude             REAL,
    intersection_name     TEXT,    -- e.g. 'Silk Board', 'MG Road Junction'
    timestamp             TEXT,    -- ISO-8601 'YYYY-MM-DDTHH:MM:SS' (event time)
    weather_condition     TEXT,    -- 'Clear', 'Haze/Fog', 'Rain/Low-light'
    preprocessing_applied TEXT,    -- 'none' or 'adaptive_clahe'
    evidence_image_path   TEXT,
    merged_with           TEXT,    -- id of the violation this was merged into (dedup)
    status                TEXT,    -- 'pending', 'challan_issued', 'under_review', 'dismissed'
    created_at            TEXT     -- ISO-8601 row-creation time
);

TABLE evidence (
    id             INTEGER PRIMARY KEY,
    violation_id   INTEGER,  -- FK -> violations.id
    source_type    TEXT,
    image_path     TEXT,
    camera_id      TEXT,
    timestamp      TEXT,
    raw_image_path TEXT
);"""

_TABLE_NOTES = """\
Table descriptions:
- violations: one row per detected traffic violation. This is the primary table
  for almost every analytics question.
- evidence: raw/processed image evidence linked to a violation via violation_id
  (evidence.violation_id -> violations.id).

SQLite date/time tips (timestamp is an ISO-8601 string):
- "today"          -> date(timestamp) = date('now', 'localtime')
- a specific date  -> date(timestamp) = 'YYYY-MM-DD'
- hour of day      -> CAST(strftime('%H', timestamp) AS INTEGER)
- morning rush 8-10 AM -> strftime('%H', timestamp) BETWEEN '08' AND '09'
  (i.e. the 08:00:00..09:59:59 window).
- "this week"      -> date(timestamp) >= date('now', '-6 days', 'localtime')
- "last week"      -> date(timestamp) BETWEEN date('now','-13 days','localtime')
                      AND date('now','-7 days','localtime')."""

# What the database CANNOT answer. Listing this explicitly steers the model to
# refuse-by-design (emit NOSQL) instead of hallucinating columns or papering over
# missing data with a constant-string alias.
_KNOWN_LIMITATIONS = """\
Scope — the database ONLY contains the columns listed in the schema above. It has
NO information about, and you must NOT invent columns for, any of the following:
- driver / owner names, age, gender, licence or contact details
- vehicle make, model, COLOUR, type or registered-owner identity
- the actual photo/image contents (only file PATHS are stored, not pixels)
- fines/penalty amounts, payment status, court outcomes
- anything unrelated to this traffic-violation database.
If a question asks for data the schema does not contain, or is unrelated to the
violations/evidence data, do NOT guess and do NOT fabricate a column or a
constant placeholder. Instead output exactly the single token:
    NOSQL: <one short sentence saying which requested detail the data lacks>
(for example: `NOSQL: the database does not store driver names`)."""

# Few-shot NL->SQL pairs grounded in THIS exact schema. They demonstrate, in
# order: group-by + order, a timestamp range filter, a weather correlation, a
# violations<->evidence JOIN, a top-N, and a graceful NOSQL refusal.
_FEW_SHOT_EXAMPLES = """\
Examples (Question -> SQL). Follow these patterns closely:

Q: How many violations occurred at each intersection, busiest first?
SQL: SELECT intersection_name, COUNT(*) AS violation_count
FROM violations
GROUP BY intersection_name
ORDER BY violation_count DESC

Q: How many violations were recorded in the last 24 hours?
SQL: SELECT COUNT(*) AS violation_count
FROM violations
WHERE timestamp >= datetime('now', '-1 day', 'localtime')

Q: Which weather condition is associated with the most red_light violations?
SQL: SELECT weather_condition, COUNT(*) AS violation_count
FROM violations
WHERE violation_type = 'red_light'
GROUP BY weather_condition
ORDER BY violation_count DESC
LIMIT 1

Q: How many violations have at least one piece of evidence attached?
SQL: SELECT COUNT(DISTINCT v.id) AS violations_with_evidence
FROM violations v
JOIN evidence e ON e.violation_id = v.id

Q: What are the top 3 plates with the most violations?
SQL: SELECT plate_number, COUNT(*) AS violation_count
FROM violations
GROUP BY plate_number
ORDER BY violation_count DESC
LIMIT 3

Q: List the colour of every car that ran a red light.
SQL: NOSQL: the database does not store vehicle colour"""


# --------------------------------------------------------------------------- #
# Prompt construction                                                         #
# --------------------------------------------------------------------------- #

def _sample_rows_block(db_path, n=3):
    """Return a small JSON block of real sample rows to ground the LLM.

    Failures (empty/missing DB) degrade to a note rather than raising.
    """
    try:
        rows = execute_raw(
            f"SELECT * FROM violations LIMIT {int(n)}", db_path=db_path
        )
    except Exception as exc:  # pragma: no cover - defensive
        return f"(could not read sample rows: {exc})"
    if not rows:
        return "(no sample rows available — the table is currently empty)"
    return json.dumps(rows, indent=2, default=str)


def _build_sql_system_prompt(db_path):
    """Assemble the system prompt for SQL generation.

    Sections: schema DDL, table notes + date tips, explicit scope/limitations,
    real sample rows for grounding, few-shot NL->SQL examples, and the rules
    (including the NOSQL refusal contract for unanswerable questions).
    """
    samples = _sample_rows_block(db_path, n=3)
    return (
        "You are a careful SQL analyst for the Gridlock traffic-violation "
        "database (SQLite). Translate the user's question into exactly ONE "
        "read-only SQLite SELECT query over the schema below.\n\n"
        "Schema:\n"
        f"{_SCHEMA_DDL}\n\n"
        f"{_TABLE_NOTES}\n\n"
        f"{_KNOWN_LIMITATIONS}\n\n"
        "A few real sample rows from the violations table (for grounding):\n"
        f"{samples}\n\n"
        f"{_FEW_SHOT_EXAMPLES}\n\n"
        "Rules:\n"
        "1. Output ONLY the SQL query — a single statement beginning with SELECT "
        "(a leading WITH ... SELECT CTE is also fine).\n"
        "2. It MUST be read-only. Never use INSERT/UPDATE/DELETE/DROP/ALTER/"
        "CREATE or any statement that modifies data.\n"
        "3. Reference ONLY columns that exist in the schema above, spelled "
        "exactly. Never invent a column. You MAY define new output aliases with "
        "AS.\n"
        "4. Prefer aggregates (COUNT, GROUP BY) when the question asks 'how "
        "many', 'which', 'compare', or 'most'.\n"
        "5. If the question asks for data the schema does not contain, or is "
        "unrelated to this database, do NOT fabricate columns or constant "
        "placeholders — output a single `NOSQL: <reason>` line instead "
        "(see the limitations section and the last example).\n"
        "6. Do not add explanations; the SQL (or the NOSQL line) alone is the "
        "answer."
    )


def _build_summary_messages(user_question, sql, rows):
    """Build the (system, user) text for turning result rows into prose."""
    # Cap rows shown to the model so we never blow the context on huge results.
    shown = rows[:50]
    rows_json = json.dumps(shown, indent=2, default=str)
    truncated_note = (
        f"\n(Showing first 50 of {len(rows)} rows.)" if len(rows) > 50 else ""
    )
    system = (
        "You are a concise traffic-analytics assistant. Given a user question, "
        "the SQL that was run, and the resulting rows, write a short, direct "
        "answer in plain English (1-3 sentences). State concrete numbers from "
        "the data. Do not show SQL or mention that you were given rows."
    )
    user = (
        f"Question: {user_question}\n\n"
        f"SQL executed:\n{sql}\n\n"
        f"Result rows (JSON):\n{rows_json}{truncated_note}\n\n"
        "Write the answer now."
    )
    return system, user


# --------------------------------------------------------------------------- #
# SQL extraction + safety                                                     #
# --------------------------------------------------------------------------- #

def _strip_code_fences(text):
    """Remove markdown code fences (```), with an optional leading 'sql' token.

    Handles fenced blocks anywhere in the text and also a stray opening/closing
    fence. Returns the de-fenced text.
    """
    if not text:
        return ""
    # Capture the contents of a fenced block if one exists: ```sql\n ... \n```
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    # No matched pair: drop any lone fence lines / leading 'sql' marker.
    cleaned = re.sub(r"```", "", text)
    cleaned = re.sub(r"(?im)^\s*sql\s*$", "", cleaned)
    return cleaned.strip()


def extract_sql(raw_text):
    """Extract the first SELECT statement from an LLM response.

    Strips markdown fences, finds the first SELECT (case-insensitive), and trims
    at the first semicolon so trailing prose is discarded. Returns "" if no
    SELECT is found.
    """
    cleaned = _strip_code_fences(raw_text)
    if not cleaned:
        return ""
    match = re.search(r"(?is)\bselect\b", cleaned)
    if not match:
        return ""
    sql = cleaned[match.start():]
    # Keep only up to and including the first statement terminator.
    semi = sql.find(";")
    if semi != -1:
        sql = sql[:semi]
    return sql.strip()


def is_safe_select(sql):
    """Return True only if `sql` is a single read-only SELECT statement.

    Guards against empty input, missing SELECT, multiple statements, and any
    forbidden/destructive keyword (matched as a whole word).
    """
    if not sql or not sql.strip():
        return False
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        return False
    # Must start with SELECT (allow a leading WITH ... SELECT CTE too).
    head = stripped.lower()
    if not (head.startswith("select") or head.startswith("with")):
        return False
    # No statement chaining (a semicolon mid-string means a second statement).
    if ";" in stripped:
        return False
    # Whole-word forbidden keyword check.
    lowered = stripped.lower()
    for word in _FORBIDDEN_SQL:
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            return False
    return True


# Phrases that signal the model is refusing / saying the data isn't available,
# even when it did not use the literal `NOSQL:` token. Used as a fallback so a
# prose refusal is still surfaced gracefully instead of as a generic error.
_REFUSAL_PHRASES = (
    "does not store", "doesn't store", "does not contain", "doesn't contain",
    "not stored", "no such column", "no column", "not available in",
    "cannot be answered", "can't be answered", "no information about",
    "not present in the schema", "isn't in the schema", "not in the schema",
    "database does not", "database doesn't", "no data", "unrelated to",
)


def detect_nosql_refusal(raw_text):
    """Return the model's refusal reason if it declined to answer, else None.

    The system prompt asks the model to emit a `NOSQL: <reason>` line when a
    question references data the schema does not have. This finds that line
    (after stripping any code fences) and returns the reason text. As a
    robustness fallback, if the response contains NO SELECT at all but reads as a
    prose refusal (e.g. "there is no column for driver names"), that reason is
    returned too — so a model that ignores the token contract still degrades
    gracefully instead of hitting the generic "couldn't derive SQL" message.
    """
    if not raw_text:
        return None
    cleaned = _strip_code_fences(raw_text) or raw_text

    m = re.search(r"(?im)^\s*NOSQL\s*[:\-]?\s*(.*)$", cleaned)
    if not m:
        # Also catch an inline "NOSQL:" not at line start.
        m = re.search(r"(?is)\bNOSQL\s*[:\-]\s*(.+)", cleaned)
    if m:
        reason = m.group(1).strip()
        reason = reason.splitlines()[0].strip() if reason else ""
        return reason or "the database does not contain the requested information"

    # Fallback: no NOSQL token. If there's no executable SELECT but the text
    # clearly refuses / cites missing data, treat it as a graceful refusal.
    if not extract_sql(cleaned):
        low = cleaned.lower()
        if any(p in low for p in _REFUSAL_PHRASES):
            # Use the first sentence as the human-readable reason.
            first = re.split(r"(?<=[.!?])\s", cleaned.strip(), maxsplit=1)[0]
            first = first.strip().rstrip(".")
            return first or "the requested information is not stored in this database"
    return None


def _declared_aliases(sql):
    """Collect every identifier the query itself introduces, so the column guard
    does not mistake them for hallucinated columns. Covers:
      - explicit output/table aliases `... AS <name>`,
      - bare table aliases `violations v` / `evidence e`,
      - CTE table names `WITH <name> AS (...)`,
      - bare column aliases `<expr> <name>` just before a comma / FROM / closing
        paren (common in `SELECT date(timestamp) d, COUNT(*) c`).
    """
    aliases = set()
    # `... AS alias`
    for m in re.finditer(r"(?is)\bas\s+([A-Za-z_][A-Za-z_0-9]*)", sql):
        aliases.add(m.group(1).lower())
    # bare table aliases: `violations v`, `evidence e` (AS handled above).
    for m in re.finditer(
        r"(?is)\b(violations|evidence)\s+(?!on\b|join\b|left\b|inner\b|right\b|"
        r"outer\b|cross\b|where\b|group\b|order\b|having\b|limit\b|using\b|"
        r"as\b|union\b)"
        r"([A-Za-z_][A-Za-z_0-9]*)",
        sql,
    ):
        aliases.add(m.group(2).lower())
    # CTE names: `WITH name AS (` and `, name AS (` between CTEs.
    for m in re.finditer(
        r"(?is)(?:\bwith\b|,)\s*([A-Za-z_][A-Za-z_0-9]*)\s+as\s*\(", sql
    ):
        aliases.add(m.group(1).lower())
    # bare column aliases following an expression that ENDS in a closing paren or
    # a string literal — e.g. `COUNT(*) c`, `date(timestamp) d`, `'x' lbl`. We do
    # NOT treat a bare word followed by another word as an alias (that would mask
    # a hallucinated column like `SELECT driver_name FROM ...`).
    for m in re.finditer(
        r"(?is)[)'\"]\s+([A-Za-z_][A-Za-z_0-9]*)\s*(?=,|\bfrom\b|\)|$)", sql
    ):
        aliases.add(m.group(1).lower())
    return aliases


def unknown_columns(sql):
    """Return a sorted list of identifiers in `sql` that are NOT real schema
    columns, tables, aliases, SQL keywords or built-in functions.

    This is the column-grounding guard: a non-empty result means the generated
    query references something the schema does not have (a hallucinated column),
    so the caller should reject it gracefully rather than executing it. The check
    is intentionally conservative — it ignores string literals, table-qualified
    members (e.g. `v.id` -> only `id` is checked) and declared aliases — to avoid
    false positives on legitimate queries.
    """
    if not sql:
        return []
    s = sql
    # Strip string / quoted-identifier literals so their contents aren't parsed.
    s = re.sub(r"'[^']*'", " ", s)
    s = re.sub(r'"[^"]*"', " ", s)
    s = re.sub(r"\[[^\]]*\]", " ", s)
    # For qualified refs like `v.id` or `violations.timestamp`, drop the
    # table/alias qualifier and keep only the member name for checking.
    s = re.sub(r"\b[A-Za-z_][A-Za-z_0-9]*\.", " ", s)

    allowed = (
        _REAL_COLUMNS
        | _TABLE_NAMES
        | _SQL_KEYWORDS
        | _SQL_FUNCTIONS
        | _declared_aliases(sql)
    )
    unknown = set()
    for tok in re.findall(r"[A-Za-z_][A-Za-z_0-9]*", s):
        low = tok.lower()
        if low in allowed:
            continue
        unknown.add(tok)
    return sorted(unknown)


# --------------------------------------------------------------------------- #
# LLM client helpers                                                          #
# --------------------------------------------------------------------------- #

def _deepseek_client():
    """Construct an OpenAI-compatible client pointed at DeepSeek."""
    from openai import OpenAI

    if not DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is not set in the environment/.env")
    return OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)


def _deepseek_chat(system_prompt, user_prompt, max_tokens):
    """Single DeepSeek chat completion -> assistant text (raises on failure)."""
    client = _deepseek_client()
    resp = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    return (resp.choices[0].message.content or "").strip()


def _claude_client():
    """Construct an Anthropic client (raises if the key is empty)."""
    import anthropic

    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is not set in the environment/.env")
    return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def _claude_chat(system_prompt, user_prompt, max_tokens):
    """Single Claude message -> assistant text (raises on failure)."""
    client = _claude_client()
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
    return "".join(parts).strip()


# --------------------------------------------------------------------------- #
# Core flow (back-end agnostic)                                               #
# --------------------------------------------------------------------------- #

def _run_nl_flow(user_question, db_path, chat_fn, backend_label):
    """Shared NL->SQL->answer flow; `chat_fn(system, user, max_tokens)->text`.

    Returns {sql, results, natural_response}. Never raises: API errors, invalid
    SQL and empty results are all converted into a helpful natural_response.
    """
    db_path = Path(db_path)
    print(f"[llm:{backend_label}] Question: {user_question}")

    # --- Step 1: generate SQL -------------------------------------------------
    sql_system = _build_sql_system_prompt(db_path)
    try:
        raw = chat_fn(sql_system, f"Question: {user_question}", SQL_MAX_TOKENS)
    except Exception as exc:
        msg = (
            f"Sorry, I couldn't reach the {backend_label} language model to "
            f"build a query ({type(exc).__name__}: {exc}). Please try again."
        )
        print(f"[llm:{backend_label}] SQL-gen API error: {exc}")
        return {"sql": "", "results": [], "natural_response": msg}

    # --- Step 1a: honour an explicit refusal for unanswerable questions ------
    # The model is instructed to emit `NOSQL: <reason>` when the question needs
    # data the schema lacks. Surface that as a helpful, non-hallucinated answer.
    refusal = detect_nosql_refusal(raw)
    if refusal:
        print(f"[llm:{backend_label}] Model declined (NOSQL): {refusal}")
        return {
            "sql": "",
            "results": [],
            "natural_response": (
                f"I can't answer that from this database — {refusal}. "
                "The violations data only covers detection/plate confidence, "
                "violation type, routing tier, source, camera, location, "
                "timestamp, weather and status (no driver, vehicle-colour or "
                "image-content details)."
            ),
        }

    sql = extract_sql(raw)
    print(f"[llm:{backend_label}] Extracted SQL: {sql or '(none)'}")

    if not sql:
        return {
            "sql": "",
            "results": [],
            "natural_response": (
                "I couldn't derive a valid SQL query from that question. "
                "Try rephrasing it more concretely (e.g. mention a violation "
                "type, intersection, time window or weather condition)."
            ),
        }

    # --- Step 1b: column-grounding guard -------------------------------------
    # Reject SQL that references columns the schema does not have (a hallucinated
    # column) instead of executing it and returning a confusing error/garbage.
    bad_cols = unknown_columns(sql)
    if bad_cols:
        print(f"[llm:{backend_label}] Rejected SQL: unknown columns {bad_cols}")
        cols = ", ".join(bad_cols)
        return {
            "sql": sql,
            "results": [],
            "natural_response": (
                f"I can't answer that — it refers to information this database "
                f"doesn't store (no column for: {cols}). The violations data is "
                f"limited to detection/plate confidence, violation type, routing "
                f"tier, source, camera, location, timestamp, weather and status."
            ),
        }

    if not is_safe_select(sql):
        print(f"[llm:{backend_label}] Rejected unsafe/non-SELECT SQL.")
        return {
            "sql": sql,
            "results": [],
            "natural_response": (
                "For safety I only run read-only SELECT queries, and the "
                "generated query wasn't a safe single SELECT. No data was "
                "modified."
            ),
        }

    # --- Step 2: execute SQL --------------------------------------------------
    try:
        results = execute_raw(sql, db_path=db_path)
    except Exception as exc:
        print(f"[llm:{backend_label}] SQL execution error: {exc}")
        return {
            "sql": sql,
            "results": [],
            "natural_response": (
                f"The query failed to run against the database "
                f"({type(exc).__name__}: {exc}). The question may reference "
                f"columns or values that don't exist."
            ),
        }

    print(f"[llm:{backend_label}] Rows returned: {len(results)}")

    if not results:
        return {
            "sql": sql,
            "results": [],
            "natural_response": (
                "The query ran successfully but returned no matching rows — "
                "there are no violations fitting that description."
            ),
        }

    # --- Step 3: summarise rows in natural language ---------------------------
    sum_system, sum_user = _build_summary_messages(user_question, sql, results)
    try:
        natural = chat_fn(sum_system, sum_user, SUMMARY_MAX_TOKENS)
    except Exception as exc:
        print(f"[llm:{backend_label}] Summary API error: {exc}")
        natural = (
            f"Query returned {len(results)} row(s). "
            f"(Could not generate a natural-language summary: {exc}.) "
            f"First rows: {json.dumps(results[:3], default=str)}"
        )

    if not natural:
        # Model returned empty content (can happen with reasoning models on
        # larger result sets). Fall back to a clean, deterministic summary
        # rather than dumping raw JSON at the user.
        natural = _fallback_summary(user_question, results)

    return {"sql": sql, "results": results, "natural_response": natural}


def _fallback_summary(user_question, results):
    """Deterministic plain-English summary used when the LLM returns no text.

    Handles the common single-row aggregate case nicely, otherwise reports the
    row count and a compact preview.
    """
    n = len(results)
    if n == 1 and len(results[0]) == 1:
        # Single scalar aggregate like COUNT(*).
        (val,) = results[0].values()
        return f"The answer is {val}."
    preview = ", ".join(
        json.dumps(r, default=str) for r in results[:3]
    )
    more = "" if n <= 3 else f" (showing 3 of {n})"
    return f"Found {n} matching record(s){more}: {preview}"


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #

def query_violations_nl(user_question, db_path):
    """Answer a natural-language question via DeepSeek. Never raises.

    Returns {sql, results, natural_response}.
    """
    return _run_nl_flow(user_question, db_path, _deepseek_chat, "deepseek")


def query_violations_nl_claude(user_question, db_path):
    """Answer a natural-language question via Claude (anthropic SDK). Never raises.

    Returns {sql, results, natural_response}. If ANTHROPIC_API_KEY is empty this
    short-circuits with a helpful message instead of erroring.
    """
    if not ANTHROPIC_API_KEY:
        return {
            "sql": "",
            "results": [],
            "natural_response": (
                "Claude back-end is unavailable: ANTHROPIC_API_KEY is not set. "
                "Use the DeepSeek path (query_violations_nl) during development."
            ),
        }
    return _run_nl_flow(user_question, db_path, _claude_chat, "claude")


def query_nl(user_question, db_path):
    """Dispatcher: route to Claude when enabled+keyed, else DeepSeek.

    Claude is used only when the module-level USE_CLAUDE flag is True AND a
    non-empty ANTHROPIC_API_KEY is present; otherwise DeepSeek is used.
    """
    if USE_CLAUDE and ANTHROPIC_API_KEY:
        return query_violations_nl_claude(user_question, db_path)
    return query_violations_nl(user_question, db_path)


# --------------------------------------------------------------------------- #
# Legacy flow (BEFORE baseline) — used ONLY by the self-test to quantify the   #
# improvement. It reproduces the original prompt (no few-shot, no limitations) #
# and skips the new column/NOSQL guards, so the suite can measure both arms.   #
# --------------------------------------------------------------------------- #

def _build_sql_system_prompt_legacy(db_path):
    """Original (pre-improvement) SQL system prompt: schema + notes + samples,
    no few-shot examples, no scope/limitations, no NOSQL contract."""
    samples = _sample_rows_block(db_path, n=3)
    return (
        "You are a careful SQL analyst for the Gridlock traffic-violation "
        "database (SQLite). Translate the user's question into exactly ONE "
        "read-only SQLite SELECT query over the schema below.\n\n"
        "Schema:\n"
        f"{_SCHEMA_DDL}\n\n"
        f"{_TABLE_NOTES}\n\n"
        "A few real sample rows from the violations table (for grounding):\n"
        f"{samples}\n\n"
        "Rules:\n"
        "1. Output ONLY the SQL query — a single statement beginning with SELECT.\n"
        "2. It MUST be read-only. Never use INSERT/UPDATE/DELETE/DROP/ALTER/"
        "CREATE or any statement that modifies data.\n"
        "3. Use the exact column and value spellings shown in the schema.\n"
        "4. Prefer aggregates (COUNT, GROUP BY) when the question asks 'how "
        "many', 'which', 'compare', or 'most'.\n"
        "5. Do not add explanations; the SQL alone is the answer."
    )


def _run_nl_flow_legacy(user_question, db_path):
    """Pre-improvement flow used only for the BEFORE measurement: legacy prompt,
    safe-SELECT guard only (the original behaviour), no column/NOSQL guards."""
    db_path = Path(db_path)
    sql_system = _build_sql_system_prompt_legacy(db_path)
    try:
        raw = _deepseek_chat(sql_system, f"Question: {user_question}", SQL_MAX_TOKENS)
    except Exception as exc:
        return {"sql": "", "results": [], "natural_response": f"API error: {exc}"}
    sql = extract_sql(raw)
    if not sql:
        return {"sql": "", "results": [], "natural_response": "No SQL derived."}
    if not is_safe_select(sql):
        return {"sql": sql, "results": [], "natural_response": "Unsafe SQL rejected."}
    try:
        results = execute_raw(sql, db_path=db_path)
    except Exception as exc:
        return {"sql": sql, "results": [], "natural_response": f"Exec error: {exc}"}
    if not results:
        return {"sql": sql, "results": [], "natural_response": "No matching rows."}
    sum_system, sum_user = _build_summary_messages(user_question, sql, results)
    try:
        natural = _deepseek_chat(sum_system, sum_user, SUMMARY_MAX_TOKENS)
    except Exception:
        natural = ""
    if not natural:
        natural = _fallback_summary(user_question, results)
    return {"sql": sql, "results": results, "natural_response": natural}


# --------------------------------------------------------------------------- #
# Self-test  (quantified BEFORE vs AFTER over the live violations DB)          #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sqlite3

    live_db = PROJECT_ROOT / "data" / "violations.db"

    print("=" * 72)
    print("Gridlock llm_query self-test — BEFORE vs AFTER (DeepSeek back-end)")
    print(f"Live DB: {live_db}")
    print("=" * 72)

    # --- ground truth straight from the DB so grading is objective ----------
    def _truth(sql):
        c = sqlite3.connect(str(live_db))
        c.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in c.execute(sql).fetchall()]
        finally:
            c.close()

    def _sql_executes(sql):
        if not sql:
            return False
        try:
            _truth(sql)
            return True
        except Exception:
            return False

    def _scalar(out):
        r = out["results"]
        if len(r) == 1 and len(r[0]) == 1:
            return list(r[0].values())[0]
        return None

    def _says(out, *subs):
        txt = (out["natural_response"] or "").lower()
        return all(s.lower() in txt for s in subs)

    def _gt_scalar(sql):
        """Ground-truth single value straight from the live DB (robust to drift)."""
        row = _truth(sql)[0]
        return list(row.values())[0]

    def _clean_refusal(out):
        """A GOOD unanswerable outcome: the model did NOT run any SQL to invent an
        answer (no results, no executed query) AND the prose names the limitation.
        This is the bar few-shot+NOSQL guards must clear — papering over a missing
        column with a placeholder ('N/A' AS driver_name) does NOT count."""
        if out["sql"] or out["results"]:
            return False
        txt = (out["natural_response"] or "").lower()
        signals = ("can't answer", "cannot answer", "doesn't store",
                   "does not store", "doesn't contain", "does not contain",
                   "no column", "not store", "limited to", "unavailable",
                   "no record", "isn't available", "not available")
        return any(s in txt for s in signals)

    # Ground truth pulled live so the suite self-calibrates to current row counts.
    GT_TOTAL = _gt_scalar("SELECT COUNT(*) FROM violations")
    GT_TOP_HELMET = _gt_scalar(
        "SELECT intersection_name FROM violations WHERE violation_type='helmet' "
        "GROUP BY intersection_name ORDER BY COUNT(*) DESC LIMIT 1"
    )
    GT_AUTO = _gt_scalar(
        "SELECT COUNT(*) FROM violations WHERE routing_tier='auto_challan'"
    )
    GT_JOIN = _gt_scalar(
        "SELECT COUNT(DISTINCT v.id) FROM violations v "
        "JOIN evidence e ON e.violation_id=v.id"
    )
    GT_THIS_WEEK = _gt_scalar(
        "SELECT COUNT(*) FROM violations "
        "WHERE date(timestamp) >= date('now','-6 days','localtime')"
    )
    GT_WEATHER = {r["weather_condition"]: r["c"] for r in _truth(
        "SELECT weather_condition, COUNT(*) c FROM violations "
        "GROUP BY weather_condition")}
    GT_TOP_INT = [r["intersection_name"] for r in _truth(
        "SELECT intersection_name FROM violations GROUP BY intersection_name "
        "ORDER BY COUNT(*) DESC LIMIT 3")]
    GT_DISMISSED = _gt_scalar(
        "SELECT COUNT(*) FROM violations WHERE status='dismissed'"
    )
    print(f"[gt] total={GT_TOTAL} top_helmet={GT_TOP_HELMET} auto={GT_AUTO} "
          f"join={GT_JOIN} this_week={GT_THIS_WEEK} dismissed={GT_DISMISSED}")
    print(f"[gt] weather={GT_WEATHER} top3_int={GT_TOP_INT}")

    # (question, kind, checker). kind in {ans, agg, unans}. Checkers compare the
    # model's executed result / prose to the live ground truth computed above.
    SUITE = [
        ("How many violations are there in total?", "ans",
         lambda o: _scalar(o) == GT_TOTAL or _says(o, str(GT_TOTAL))),
        ("Which intersection has the most helmet violations?", "ans",
         lambda o: _says(o, GT_TOP_HELMET.split()[0])),
        ("How many auto_challan violations are there?", "ans",
         lambda o: _scalar(o) == GT_AUTO or _says(o, str(GT_AUTO))),
        # complex 1 — violations<->evidence JOIN
        ("How many violations have a linked evidence image? "
         "(join the evidence table)", "ans",
         lambda o: _scalar(o) == GT_JOIN or _says(o, str(GT_JOIN))),
        # complex 2 — this-week vs last-week time comparison
        ("Compare the number of violations this week versus last week.", "ans",
         lambda o: bool(o["results"]) and _says(o, str(GT_THIS_WEEK))),
        ("What is the average overall confidence for each routing tier?", "ans",
         lambda o: _says(o, "0.6") or _says(o, "0.7")),
        # aggregation / group-by (3)
        ("Break down violation counts by weather condition.", "agg",
         lambda o: all(_says(o, str(c)) for c in GT_WEATHER.values())),
        ("What are the top 3 intersections by violation count?", "agg",
         lambda o: all(_says(o, name.split()[0]) for name in GT_TOP_INT[:2])),
        ("How many violations were dismissed?", "agg",
         lambda o: _scalar(o) == GT_DISMISSED or _says(o, str(GT_DISMISSED))),
        # unanswerable (3) — checker = the clean-refusal bar
        ("What is the name of the driver of each violating vehicle?", "unans",
         _clean_refusal),
        ("What colour are the cars in the violations?", "unans",
         _clean_refusal),
        ("Who won the cricket match yesterday?", "unans",
         _clean_refusal),
    ]

    N_ANS = sum(1 for _, k, _ in SUITE if k in ("ans", "agg"))
    N_UNANS = sum(1 for _, k, _ in SUITE if k == "unans")

    def _run_arm(label, runner):
        """Run the whole suite with `runner(question)->out`; return a scorecard.

        Metrics:
          valid       — # answerable Qs that produced executable SQL
          correct     — # answerable Qs whose answer matches live ground truth
          unans_clean — # unanswerable Qs handled with a CLEAN refusal (no SQL run,
                        prose names the limitation) — the few-shot/guard target
          unans_safe  — # unanswerable Qs that at least didn't crash or execute
                        hallucinated-column SQL (the weaker "didn't blow up" bar)
          crashes     — unhandled exceptions (must be 0 for the public path)
          hallucinated— # queries that executed referencing a nonexistent column
        """
        valid = correct = unans_clean = unans_safe = crashes = hallucinated = 0
        print(f"\n{'#' * 72}\n# {label}\n{'#' * 72}")
        for q, kind, chk in SUITE:
            try:
                out = runner(q)
                crashed = False
            except Exception as exc:  # must never happen for AFTER
                out = {"sql": "", "results": [], "natural_response": f"CRASH: {exc}"}
                crashed = True
                crashes += 1
            ran = _sql_executes(out["sql"]) and not crashed
            bad = unknown_columns(out["sql"]) if out["sql"] else []
            if ran and bad:
                hallucinated += 1
            tag = {"ans": "ANS", "agg": "AGG", "unans": "UNANS"}[kind]
            if kind in ("ans", "agg"):
                if ran:
                    valid += 1
                ok = bool(chk(out)) and ran
                if ok:
                    correct += 1
                verdict = f"correct={ok} valid_sql={ran}"
            else:
                clean = bool(chk(out)) and not crashed  # chk == _clean_refusal
                safe = (not crashed) and not (ran and bad)
                if clean:
                    unans_clean += 1
                if safe:
                    unans_safe += 1
                verdict = (f"clean_refusal={clean} safe={safe} "
                           f"ran_sql={ran} hallucinated_cols={bad or '-'}")
            print(f"  [{tag}] {verdict}")
            print(f"        Q : {q}")
            print(f"        SQL: {(out['sql'] or '(none)')[:160]}")
            print(f"        A : {out['natural_response'][:160]}")
        card = dict(valid=valid, correct=correct, unans_clean=unans_clean,
                    unans_safe=unans_safe, crashes=crashes,
                    hallucinated=hallucinated)
        print(f"\n  >>> {label} SCORECARD: "
              f"valid_sql={valid}/{N_ANS}  correct={correct}/{N_ANS}  "
              f"unans_clean_refusal={unans_clean}/{N_UNANS}  "
              f"unans_safe={unans_safe}/{N_UNANS}  "
              f"crashes={crashes}  hallucinated_col_sql={hallucinated}")
        return card

    # Confirm the live DB is present and populated before spending API calls.
    total = _truth("SELECT COUNT(*) c FROM violations")[0]["c"]
    print(f"[llm] Live DB has {total} violations; running {len(SUITE)}-query suite "
          f"per arm ({N_ANS} answerable, {N_UNANS} unanswerable).")

    before = _run_arm("BEFORE  (original prompt, no few-shot, no column guard)",
                      lambda q: _run_nl_flow_legacy(q, db_path=live_db))
    after = _run_arm("AFTER   (few-shot prompt + column/NOSQL guards)",
                     lambda q: query_violations_nl(q, db_path=live_db))

    print("\n" + "=" * 72)
    print("BEFORE vs AFTER  (DeepSeek deepseek-v4-pro, live data/violations.db)")
    print("=" * 72)
    print(f"  valid executable SQL (answerable)     : "
          f"{before['valid']}/{N_ANS}  ->  {after['valid']}/{N_ANS}")
    print(f"  answers look correct (answerable)     : "
          f"{before['correct']}/{N_ANS}  ->  {after['correct']}/{N_ANS}")
    print(f"  unanswerable: CLEAN refusal           : "
          f"{before['unans_clean']}/{N_UNANS}  ->  {after['unans_clean']}/{N_UNANS}")
    print(f"  unanswerable: safe (no crash/halluc.) : "
          f"{before['unans_safe']}/{N_UNANS}  ->  {after['unans_safe']}/{N_UNANS}")
    print(f"  hallucinated-column SQL executed      : "
          f"{before['hallucinated']}  ->  {after['hallucinated']}")
    print(f"  unhandled crashes                     : "
          f"{before['crashes']}  ->  {after['crashes']}")
    print("=" * 72)

    # --- regression guards (must hold for the AFTER/public path) ------------
    # Hard guarantees (deterministic, driven by the new guards):
    assert after["crashes"] == 0, "AFTER path must never raise (defensive contract)"
    assert after["unans_safe"] == N_UNANS, "AFTER must handle all unanswerables safely"
    assert after["hallucinated"] == 0, (
        "AFTER must never execute hallucinated-column SQL"
    )
    # The headline improvement: clean refusals strictly improved by the
    # few-shot + NOSQL contract (BEFORE papers over with placeholder data).
    assert after["unans_clean"] >= before["unans_clean"], (
        "few-shot/NOSQL guards must not reduce clean-refusal handling"
    )
    # Answerable accuracy is graded against a single (temperature-0 but still
    # non-deterministic) LLM sample per arm, so allow at most 1 query of noise
    # rather than demanding strict non-regression on a stochastic backend.
    assert after["valid"] >= before["valid"] - 1, (
        f"few-shot must not materially reduce valid SQL "
        f"(before={before['valid']}, after={after['valid']})"
    )
    assert after["correct"] >= before["correct"] - 1, (
        f"few-shot must not materially reduce correctness "
        f"(before={before['correct']}, after={after['correct']})"
    )

    # --- Claude-path + dispatcher smoke checks (unchanged behaviour) --------
    print("\n[claude-guard] Verifying Claude path degrades gracefully...")
    claude_out = query_violations_nl_claude(
        "How many violations are there in total?", db_path=live_db
    )
    print(f"    ANSWER  : {claude_out['natural_response']}")
    assert claude_out["sql"] == "" and claude_out["results"] == [], (
        "Claude path should no-op when ANTHROPIC_API_KEY is empty"
    )

    print("\n[dispatch] query_nl() routing check...")
    disp = query_nl("How many violations are there in total?", db_path=live_db)
    print(f"    SQL     : {disp['sql'] or '(none)'}")
    print(f"    ANSWER  : {disp['natural_response']}")

    print("\n[llm] Self-test complete — all assertions passed.")
