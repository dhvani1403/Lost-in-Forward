"""
Extra test: does enlarging a degraded image bring the reading back?

The Hindi images after 18 forwards (162 px wide) are enlarged 4x with Lanczos
resampling and sent to the same models with the same prompt. Enlarging adds no
information, so this separates two explanations for the misreadings:

  - the detail is gone from the image          -> enlarging will not help
  - the detail is there, but the model does not
    use it when the image is this small        -> enlarging will help

Answers go to results_real/raw/upscale/<model>/<image_id>.json, one file each,
and the run stops once --budget dollars have been spent on this test.

    python src/run_upscale.py --budget 0.33     run (resumes where it stopped)
    python src/run_upscale.py --score           results_final/upscale.csv
"""
import argparse
import base64
import io
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from PIL import Image

import config as C
import openrouter as OR
import run_vlm
import score

FACTOR = 4
OUT_DIR = C.RAW / "upscale"
FINAL = C.ROOT / "results_final"
# cheapest first, so a small budget still covers as many models as possible per claim
MODELS = ["google/gemma-3-27b-it", "qwen/qwen3-vl-30b-a3b-instruct",
          "anthropic/claude-haiku-5.5", "google/gemini-3.5-flash-lite"]


def images(lang="hi", condition="fwd18"):
    m = pd.read_csv(C.MANIFEST_CSV, keep_default_na=False)
    return m[(m["lang"] == lang) & (m["condition"] == condition)].sort_values(["claim_id", "template"])


def enlarged_data_url(path) -> str:
    im = Image.open(path).convert("RGB")
    im = im.resize((im.width * FACTOR, im.height * FACTOR), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def out_path(model, image_id):
    return OUT_DIR / C.model_slug(model) / f"{image_id}.json"


def ask(job):
    model, row = job
    messages = [{"role": "user", "content": [
        {"type": "text", "text": run_vlm.PROMPT},
        {"type": "image_url", "image_url": {"url": enlarged_data_url(C.ROOT / row["path"])}},
    ]}]
    result = OR.chat(model, messages, max_tokens=1500)
    parsed = OR.parse_json_reply(result.get("content", "")) if result["ok"] else None
    return {"image_id": row["image_id"], "model": model, "system": "upscale", "factor": FACTOR,
            "prompt_version": run_vlm.PROMPT_VERSION,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **result, "parse_ok": parsed is not None,
            "answer": OR.clean_fields(parsed) if parsed else None}


def spent() -> float:
    return sum(json.loads(f.read_text(encoding="utf-8")).get("cost_usd") or 0 for f in OUT_DIR.glob("*/*.json"))


def run(budget: float, claims_per_step: int = 4):
    """Whole claims at a time for all models, so stopping early leaves a balanced sample."""
    imgs = images()
    ids = sorted(imgs["claim_id"].unique())
    for i in range(0, len(ids), claims_per_step):
        if spent() >= budget:
            print(f"Budget of ${budget:.2f} reached after {i} claims.")
            break
        part = imgs[imgs["claim_id"].isin(ids[i:i + claims_per_step])]
        jobs = [(out_path(m, r["image_id"]), (m, r)) for m in MODELS for r in part.to_dict("records")]
        OR.run_jobs(jobs, ask, workers=6)
        print(f"claims {i + 1}-{i + len(part['claim_id'].unique())}: ${spent():.4f} spent so far")


def answers() -> pd.DataFrame:
    rows = []
    for f in sorted(OUT_DIR.glob("*/*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if not rec.get("ok"):
            continue
        a, repaired = OR.answer_of(rec)
        a = a or {}
        rows.append({"model": rec["model"], "image_id": rec["image_id"], "pred_text": a.get("text", ""),
                     "confidence": a.get("confidence"), "readable": a.get("readable", ""),
                     "cost_usd": rec.get("cost_usd")})
    return pd.DataFrame(rows)


def score_run():
    up = answers()
    manifest = pd.read_csv(C.MANIFEST_CSV, keep_default_na=False).set_index("image_id")
    claims = pd.read_csv(C.CLAIMS_CSV, keep_default_na=False).set_index("id")
    up["claim_id"] = up["image_id"].map(manifest["claim_id"])
    truth = [claims.loc[c, C.LANG_COLUMN["hi"]] for c in up["claim_id"]]
    up["cer"] = [score.cer(t, p or "") for t, p in zip(truth, up["pred_text"])]
    up["number_recall"] = [score.number_recall(t, p or "") for t, p in zip(truth, up["pred_text"])]
    up["confidence"] = pd.to_numeric(up["confidence"], errors="coerce")

    before = pd.read_csv(C.TABLES / "item_scores.csv")
    before = before[before["system"] == "vlm"][["model", "image_id", "cer", "number_recall", "confidence"]]
    d = up.merge(before, on=["model", "image_id"], suffixes=("_up", "_orig"))
    for s in ("up", "orig"):
        d[f"good_{s}"] = (d[f"cer_{s}"] <= 0.10).astype(float)
        d[f"cw_{s}"] = ((d[f"confidence_{s}"].fillna(-1) >= C.CONFIDENT) & (d[f"cer_{s}"] > C.BAD_CER)).astype(float)

    rng = np.random.default_rng(C.SEED)
    rows = []
    for model, g in d.groupby("model"):
        per_claim = g.groupby("claim_id")[["cer_orig", "cer_up"]].mean()
        diff = (per_claim["cer_up"] - per_claim["cer_orig"]).to_numpy()
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        rows.append({
            "model": C.DISPLAY_NAMES.get(model, model), "n_images": len(g), "n_claims": len(per_claim),
            "cer_orig": g["cer_orig"].mean(), "cer_up": g["cer_up"].mean(),
            "cer_change": diff.mean(), "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5),
            "read_well_orig": g["good_orig"].mean(), "read_well_up": g["good_up"].mean(),
            "number_recall_orig": g["number_recall_orig"].mean(), "number_recall_up": g["number_recall_up"].mean(),
            "confidence_orig": g["confidence_orig"].mean(), "confidence_up": g["confidence_up"].mean(),
            "conf_wrong_orig": g["cw_orig"].mean(), "conf_wrong_up": g["cw_up"].mean(),
            "cost_usd": g["cost_usd"].sum(),
        })
    out = pd.DataFrame(rows)
    out.to_csv(FINAL / "upscale.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())
    print(f"total spent on this test: ${spent():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=0.33, help="stop after this many dollars")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    score_run() if args.score else run(args.budget)
