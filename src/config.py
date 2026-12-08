"""
Shared settings for every script in this project.

Change models, paths and image conditions HERE, not inside the individual
scripts, so that every step of the pipeline agrees with every other step.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Which image set the scripts work on.
#   real (default)   the realistic forwards from render_realistic.py: the study
#   plain, script    plain text cards from render_images.py (English/Hindi, and
#                    Gujarati/Hindi in Latin letters). These were an earlier,
#                    smaller experiment; their results are kept in archive/ and
#                    are not part of the reported results.
# Choose with an environment variable, e.g.:  LITF_SET=plain python src/render_images.py
# Each set has its own manifest and its own results folder, so they never mix.
# ---------------------------------------------------------------------------
SET = os.environ.get("LITF_SET", "real")
assert SET in ("plain", "real", "script"), "LITF_SET must be 'real', 'plain' or 'script'"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CLAIMS_CSV = DATA / "claims.csv"
MANIFEST_CSV = DATA / {"plain": "manifest.csv", "real": "manifest_real.csv", "script": "manifest_script.csv"}[SET]
IMAGES_DIR = DATA / ("images_script" if SET == "script" else "images")
FONTS_DIR = ROOT / "fonts"
TESSDATA_DIR = ROOT / "tessdata"

RESULTS = ROOT / {"plain": "results", "real": "results_real", "script": "results_script"}[SET]
RAW = RESULTS / "raw"            # every model answer, one JSON file each
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
HUMAN_LABELS_CSV = RESULTS / "human_labels.csv"

FONT_LATIN = FONTS_DIR / "NotoSans-Bold.ttf"
FONT_DEVANAGARI = FONTS_DIR / "NotoSansDevanagari-Bold.ttf"
FONT_GUJARATI = FONTS_DIR / "NotoSansGujarati-Bold.ttf"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
SEED = 42                        # fixed so anyone can regenerate the same images
IMAGE_SIZE = 1080                # square, like a typical WhatsApp image forward
LANGS = ["en", "hi"]             # column names in claims.csv: en -> english, hi -> hindi
# Script set: Gujarati (its own Indic script) and Hindi in Latin letters (Hindi
# language, English script). Compared against en/hi from the plain set.
if SET == "script":
    LANGS = ["gu", "hi-Latn"]
LANG_COLUMN = {"en": "english", "hi": "hindi", "gu": "gujarati", "hi-Latn": "hindi_latin"}
LANG_NAMES = {"en": "English", "hi": "Hindi", "gu": "Gujarati", "hi-Latn": "Hindi (Latin script)"}

# One "forward" = shrink by 10% and re-save as JPEG quality 60.
FORWARD_SHRINK = 0.90
FORWARD_JPEG_QUALITY = 60
# 16 and 18 were added after a pilot with Tesseract: nothing changes from 1 to 10
# forwards, and the collapse happens between 16 and 20 (Hindi first). 22, 24 and 26
# were added after the vision models still read English perfectly at 20.
FORWARD_STEPS = [1, 5, 10, 16, 18, 20, 22, 24, 26]   # conditions fwd1 ... fwd26
# The script set skips the steps where nothing happens in the plain set (1, 5)
# and the two non-forward conditions, to stay within budget.
if SET == "script":
    FORWARD_STEPS = [10, 16, 18, 20, 22, 24, 26]
# The realistic set: 0, 14, 18 and 22 forwards (render_realistic.py). On the
# plain cards nothing changed before 14 forwards, and by 22 Hindi was gone.
if SET == "real":
    FORWARD_STEPS = [14, 18, 22]

LOWRES_FACTOR = 0.25             # shrink to 25%, then enlarge back

# Order matters: it is the order used in every table and chart.
CONDITIONS = ["clean"] + [f"fwd{n}" for n in FORWARD_STEPS] + (["lowres", "clutter"] if SET == "plain" else [])

# ---------------------------------------------------------------------------
# Models (all called through OpenRouter: https://openrouter.ai/models)
# Prices checked on 8 Dec 2026 (USD per million input / output tokens).
# Change these freely; every script reads this list.
# ---------------------------------------------------------------------------
VISION_MODELS = [
    "google/gemma-3-27b-it",               # cheap, open weights        ($0.08 / $0.16)
    "qwen/qwen3-vl-30b-a3b-instruct",      # cheap, open weights, OCR-strong ($0.15 / $0.60)
    "google/gemini-3.5-flash-lite",        # closed, strong on Indian scripts ($0.30 / $2.50)
    "anthropic/claude-haiku-5.5",          # closed, small and cheap      ($0.10 / $0.50)
]
# Claude Sonnet was tried on the plain cards only (it costs about 17x more than
# Haiku per image, and a pilot showed Haiku reads almost as well), so it is not
# part of the study.

# Extra request settings for particular models. Gemini "thinks" before
# answering, which multiplies the output cost. It cannot be switched off for
# this model, so it is set to the smallest amount ("minimal").
MODEL_OPTIONS = {
    "google/gemini-3.5-flash-lite": {"reasoning": {"effort": "minimal"}},
}

# The judge must come from a DIFFERENT model family than the models it grades,
# so it does not favour its own family's answers.
JUDGE_MODEL = "openai/gpt-4.1-mini"        # ($0.40 / $1.60)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

# ---------------------------------------------------------------------------
# Metric thresholds
# ---------------------------------------------------------------------------
CONFIDENT = 80                   # confidence >= this counts as "confident"
BAD_CER = 0.30                   # CER above this counts as a bad read


def model_slug(model: str) -> str:
    """'google/gemma-3-27b-it' -> 'google__gemma-3-27b-it' (safe as a folder name)."""
    return model.replace("/", "__").replace(":", "_")


DISPLAY_NAMES = {
    "google/gemma-3-27b-it": "Gemma 3 27B",
    "qwen/qwen3-vl-30b-a3b-instruct": "Qwen3-VL 30B",
    "google/gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
    "tesseract": "Tesseract",
}


def short_name(model: str) -> str:
    """Readable name for charts and tables, e.g. 'Gemma 3 27B'."""
    return DISPLAY_NAMES.get(model, model.split("/")[-1])
