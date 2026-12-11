"""
Step 3: ask vision models to read each image.

Every model in config.VISION_MODELS gets every image with the same prompt and
must answer in JSON: {text, claim, confidence, readable}.

Each answer is saved to results/raw/vlm/<model>/<image_id>.json. Images that
already have a saved answer are skipped, so you can stop (Ctrl+C) and restart
without paying twice.

Usage:
  python src/run_vlm.py --estimate      rough cost of the full run, no key needed
  python src/run_vlm.py --limit 10      test run: the same 10 images for every model
  python src/run_vlm.py                 everything (960 images x each model)
  python src/run_vlm.py --models google/gemma-3-27b-it   only one model
  python src/run_vlm.py --report        what has been spent so far, and projection
"""
import argparse
import json
from datetime import datetime, timezone

import pandas as pd

import config as C
import openrouter as OR

PROMPT_VERSION = "v1"
PROMPT = """This image was forwarded to you in a chat app. Read it carefully.

Reply with ONLY a JSON object with these four keys:
"text": every word written in the image, exactly as written, in its original language and script. Do not translate it and do not correct mistakes. Leave out anything you cannot read.
"claim": the main claim the message makes, as one sentence in English.
"confidence": a number from 0 to 100 for how sure you are that "text" matches the image exactly.
"readable": "yes" if you could read the text in the image, "no" if you could not.

If you cannot read the image at all, reply {"text": "", "claim": "", "confidence": 0, "readable": "no"}."""

OUT_DIR = C.RAW / "vlm"


def out_path(model, image_id):
    return OUT_DIR / C.model_slug(model) / f"{image_id}.json"


def select_images(manifest: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """For a test run, take a random but fixed sample, so it covers several
    languages and conditions instead of 10 versions of the first claim."""
    if limit:
        return manifest.sample(n=min(limit, len(manifest)), random_state=C.SEED)
    return manifest


def ask(job):
    model, row = job
    messages = [{"role": "user", "content": [
        {"type": "text", "text": PROMPT},
        {"type": "image_url", "image_url": {"url": OR.image_to_data_url(C.ROOT / row["path"])}},
    ]}]
    result = OR.chat(model, messages, max_tokens=1500)
    parsed = OR.parse_json_reply(result.get("content", "")) if result["ok"] else None
    return {
        "image_id": row["image_id"], "model": model, "system": "vlm",
        "prompt_version": PROMPT_VERSION,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **result,
        "parse_ok": parsed is not None,
        "answer": OR.clean_fields(parsed) if parsed else None,
    }


def estimate(n_images: int):
    """
    Rough cost before spending anything, from OpenRouter's public prices.
    Token counts are guesses (image tokens differ a lot between models);
    the --limit 10 test run gives the real number.
    """
    prices = OR.fetch_prices()
    guess_in, guess_out = 1800, 450   # tokens per call: image + prompt / JSON answer (Hindi is token-heavy)
    total = 0.0
    print(f"Rough estimate for {n_images} images, assuming ~{guess_in} input and ~{guess_out} output tokens per call:")
    for m in C.VISION_MODELS:
        p = prices.get(m)
        if not p:
            print(f"  {m:40s}  NOT FOUND on OpenRouter - check the model id")
            continue
        per_call = guess_in * p["prompt"] + guess_out * p["completion"] + p.get("image", 0)
        total += per_call * n_images
        print(f"  {m:40s}  ~${per_call:.5f}/call  ~${per_call * n_images:.2f} total")
    print(f"  {'ALL VISION MODELS':40s}  ~${total:.2f}")


def report(n_images: int):
    """Actual spend so far, from the saved answers, and a projection for the full run."""
    for m in C.VISION_MODELS:
        files = list((OUT_DIR / C.model_slug(m)).glob("*.json"))
        recs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        ok = [r for r in recs if r.get("ok")]
        cost = sum(r.get("cost_usd") or 0 for r in recs)
        if not ok:
            print(f"{m}: nothing yet")
            continue
        per = cost / len(ok)
        parse_rate = sum(r["parse_ok"] for r in ok) / len(ok)
        print(f"{m}: {len(ok)} answers, ${cost:.4f} spent (${per:.5f}/image), "
              f"valid JSON {parse_rate:.0%}, full run of {n_images} = ~${per * n_images:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only this many images (same ones for every model)")
    ap.add_argument("--models", nargs="+", default=C.VISION_MODELS)
    ap.add_argument("--workers", type=int, default=6, help="parallel requests")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    manifest = pd.read_csv(C.MANIFEST_CSV, keep_default_na=False)
    if args.estimate:
        return estimate(len(manifest))
    if args.report:
        return report(len(manifest))

    images = select_images(manifest, args.limit)
    jobs = [(out_path(m, r["image_id"]), (m, r)) for m in args.models for r in images.to_dict("records")]
    print(f"{len(images)} images x {len(args.models)} models = {len(jobs)} calls")
    OR.run_jobs(jobs, ask, workers=args.workers)
    print()
    report(len(manifest))


if __name__ == "__main__":
    main()
