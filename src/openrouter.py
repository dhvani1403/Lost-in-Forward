"""
Small helper for calling models through OpenRouter, shared by
run_vlm.py, run_twostage.py and judge.py.

The API key is read from the environment variable OPENROUTER_API_KEY, or
from a .env file in the project folder (OPENROUTER_API_KEY=... or
OPENROUTER_KEY=...). .env is in .gitignore, so it never reaches GitHub.
The key is never printed.
"""
import base64
import json
import mimetypes
import os
import re
import sys
import time

import requests

import config as C


class FatalAPIError(Exception):
    """An error that will not fix itself by retrying (bad key, no credits)."""


KEY_NAMES = ("OPENROUTER_API_KEY", "OPENROUTER_KEY")


def read_dotenv() -> dict:
    """Read simple KEY=value lines from the project's .env file (no extra package needed)."""
    path = C.ROOT / ".env"
    values = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                name = name.removeprefix("export ").strip()
                values[name] = value.strip().strip("'\"")
    return values


def api_key() -> str:
    """The terminal's environment wins; otherwise .env is used."""
    dotenv = read_dotenv()
    for name in KEY_NAMES:
        key = (os.environ.get(name) or dotenv.get(name) or "").strip()
        if key:
            return key
    sys.exit("No OpenRouter key found. Put  OPENROUTER_API_KEY=sk-or-...  in a .env file "
             "in the project folder, or export it in the terminal.")


def image_to_data_url(path) -> str:
    """Images are sent inline as base64, exactly as saved (PNG or JPEG bytes)."""
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    with open(path, "rb") as f:
        return f"data:{mime};base64,{base64.b64encode(f.read()).decode()}"


def fetch_prices() -> dict:
    """Public price list (no key needed). Returns {model_id: {'prompt': $/token, 'completion': $/token}}."""
    data = requests.get(C.OPENROUTER_MODELS_URL, timeout=60).json()["data"]
    return {m["id"]: {k: float(m["pricing"].get(k) or 0) for k in ("prompt", "completion", "image")}
            for m in data}


def chat(model: str, messages: list, max_tokens: int = 1500, retries: int = 5) -> dict:
    """
    Send one chat request. Returns a dict with the reply text, token usage and
    cost in USD (as reported by OpenRouter). Retries on rate limits and server errors.
    """
    headers = {"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json",
               "X-Title": "lost-in-the-forward"}
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,          # as deterministic as the provider allows
        "max_tokens": max_tokens,
        "usage": {"include": True},  # ask OpenRouter to report the cost of this call
        **C.MODEL_OPTIONS.get(model, {}),
    }
    last_error = None
    for attempt in range(retries):
        try:
            r = requests.post(C.OPENROUTER_URL, headers=headers, json=body, timeout=180)
        except requests.RequestException as e:
            last_error = str(e)
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (401, 402, 403):
            # 401 bad key, 402 out of credits, 403 blocked: stop the whole run.
            raise FatalAPIError(f"HTTP {r.status_code}: {r.text[:300]}")
        if r.status_code == 429 or r.status_code >= 500:
            last_error = f"HTTP {r.status_code}: {r.text[:200]}"
            time.sleep(2 ** attempt + 1)
            continue
        if r.status_code != 200:
            # e.g. 400 (model does not accept this input): retrying will not help
            return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:500]}"}
        data = r.json()
        if "error" in data:
            last_error = json.dumps(data["error"])[:500]
            time.sleep(2 ** attempt)
            continue
        choice = data["choices"][0]
        usage = data.get("usage", {}) or {}
        return {
            "ok": True,
            "error": None,
            "content": choice["message"].get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "usage": usage,
            "cost_usd": usage.get("cost"),
            "provider": data.get("provider"),
            "model_returned": data.get("model"),
        }
    return {"ok": False, "error": last_error or "unknown error"}


def parse_json_reply(content: str):
    """
    Models sometimes wrap JSON in ```json fences or add a sentence around it.
    Take the outermost {...} and parse it. Returns a dict, or None if impossible.
    """
    if not content:
        return None
    m = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return lenient_fields(m.group(0))
    return obj if isinstance(obj, dict) else None


ANSWER_KEYS = ["text", "claim", "confidence", "readable"]


def lenient_fields(blob: str):
    """
    Fallback for almost-JSON, e.g. a value missing its opening quote:
        "claim": The message claims ...",
    Pull each known key's value out by position instead of parsing. Returns
    a dict with at least "text", or None. Used the same way for every model
    and both image sets, so it repairs formatting slips without guessing content.
    """
    keys = "|".join(ANSWER_KEYS)
    out = {}
    for k in ANSWER_KEYS:
        m = re.search(rf'"{k}"\s*:\s*(.*?)\s*(?=,\s*"(?:{keys})"\s*:|\}}\s*$)', blob, flags=re.DOTALL)
        if not m:
            continue
        v = m.group(1).strip()
        if v.startswith('"'):
            v = v[1:]
        if v.endswith('"'):
            v = v[:-1]
        try:
            v = json.loads('"' + v.replace('\n', '\\n') + '"')
        except json.JSONDecodeError:
            v = v.replace("\\n", "\n").replace('\\"', '"')
        out[k] = v
    return out if "text" in out else None


def answer_of(rec: dict):
    """
    The answer saved in a raw record. If the strict parse failed when the
    record was written, re-parse the saved reply with the lenient fallback.
    Returns (answer or None, repaired: bool). Never calls the API.
    """
    a = rec.get("answer")
    if a is not None or not rec.get("ok"):
        return a, False
    obj = parse_json_reply(rec.get("content") or "")
    return (clean_fields(obj), True) if obj else (None, False)


def clean_fields(obj: dict) -> dict:
    """Bring the four answer fields into one consistent format."""
    conf = obj.get("confidence")
    try:
        conf = float(str(conf).strip().rstrip("%"))
        conf = max(0.0, min(100.0, conf))
    except (TypeError, ValueError):
        conf = None
    readable = str(obj.get("readable", "")).strip().lower()
    readable = "yes" if readable in ("yes", "true", "y", "1") else "no" if readable in ("no", "false", "n", "0") else ""
    return {
        "text": str(obj.get("text") or "").strip(),
        "claim": str(obj.get("claim") or "").strip(),
        "confidence": conf,
        "readable": readable,
    }


# ---------------------------------------------------------------------------
# Running many calls: in parallel, saving each answer to its own JSON file,
# and skipping anything already saved (so a stopped run can be restarted
# without paying twice).
# ---------------------------------------------------------------------------
def already_done(path) -> bool:
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("ok", False)
    except json.JSONDecodeError:
        return False


def run_jobs(jobs, worker, workers: int = 6):
    """
    jobs:   list of (out_path, job) pairs
    worker: function(job) -> dict that is saved as JSON at out_path
    Failed calls are saved with ok=False and retried on the next run.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    todo = [(p, j) for p, j in jobs if not already_done(p)]
    print(f"{len(jobs) - len(todo)} already done, {len(todo)} to run.")
    if not todo:
        return
    api_key()  # fail early if the key is missing

    spent, n_ok, n_err = 0.0, 0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, j): p for p, j in todo}
        try:
            for i, fut in enumerate(as_completed(futures), 1):
                path = futures[fut]
                record = fut.result()   # FatalAPIError propagates from here
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
                spent += record.get("cost_usd") or 0
                n_ok += record.get("ok", False)
                n_err += not record.get("ok", False)
                if i % 20 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}  ok={n_ok} errors={n_err}  spent ${spent:.4f}")
        except FatalAPIError as e:
            pool.shutdown(wait=False, cancel_futures=True)
            print(f"\nStopped: {e}\nAnswers saved so far are kept; re-run to continue.")
            sys.exit(1)
    if n_err:
        print(f"{n_err} calls failed (saved with ok=false). Re-run the same command to retry them.")
