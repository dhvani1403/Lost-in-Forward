"""Build the static explorer site in docs/ from the scored realistic set.

    python src/build_site.py          (after final_results.py)

Writes:

    docs/data/real.js        every image with every model's reading
    docs/data/summary.js     the numbers behind the charts (from results_final/)
    docs/img/real/...        web copies of the images
    docs/img/cards/...       a few plain text cards from the earlier experiment
                             (pictures only; their results are not reported)

Images up to 720 px wide are copied byte for byte (so the page shows exactly
the pixels the models saw). Larger ones are scaled to 720 px wide for the web.
The site is plain HTML + JS with no build step: open docs/index.html directly,
or let GitHub Pages serve the docs/ folder. Data is written as .js files (not
.json) so the page also works from file:// without a local server.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SITE = ROOT / "docs"
WEB_WIDTH = 720

SETS = {
    "real": {"manifest": ROOT / "data/manifest_real.csv", "results": ROOT / "results_real"},
}
# A few plain text cards (one claim, four versions, original and 22 forwards) to show
# how the rendering handles four scripts. Taken from the rendered card images.
CARDS = [("M02", lang, cond) for cond in ("clean", "fwd22") for lang in ("en", "hi", "gu", "hi-Latn")]
FINAL = ROOT / "results_final"

DISPLAY = {
    "tesseract": "Tesseract",
    "google/gemma-3-27b-it": "Gemma 3 27B",
    "qwen/qwen3-vl-30b-a3b-instruct": "Qwen3-VL 30B",
    "google/gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
}
MODEL_ORDER = list(DISPLAY.values())


def num(x, digits=6):
    """JSON-safe number (None for NaN/blank)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else round(v, digits)


def web_copy(src: Path, dest_dir: Path) -> str:
    """Copy or downscale one image; return its file name."""
    with Image.open(src) as im:
        w, h = im.size
        if w <= WEB_WIDTH:
            name = src.name
            shutil.copyfile(src, dest_dir / name)
            return name
        name = src.stem + ".webp"
        im = im.convert("RGB").resize((WEB_WIDTH, round(h * WEB_WIDTH / w)), Image.LANCZOS)
        im.save(dest_dir / name, "WEBP", quality=85, method=6)
        return name


def write_js(path: Path, key: str, obj) -> None:
    body = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    path.write_text(f"window.LITF = window.LITF || {{}};\nwindow.LITF[{json.dumps(key)}] = {body};\n")


def build_set(key: str, cfg: dict, claims: pd.DataFrame) -> tuple[dict, list] | None:
    items_csv = cfg["results"] / "tables/item_scores.csv"
    if not items_csv.exists():
        print(f"[{key}] no item_scores.csv; skipped")
        return None
    manifest = pd.read_csv(cfg["manifest"], keep_default_na=False)
    items = pd.read_csv(items_csv, keep_default_na=False)
    items = items[items["system"].isin(["tesseract", "vlm"])]
    items = items[items["image_id"].isin(manifest["image_id"])]

    img_dir = SITE / "img" / key
    img_dir.mkdir(parents=True, exist_ok=True)

    answers: dict[str, list] = {}
    for r in items.itertuples(index=False):
        name = DISPLAY.get(r.model, r.model)
        answers.setdefault(r.image_id, []).append({
            "model": name,
            "text": str(r.pred_text)[:600],
            "claim": str(r.claim)[:400],
            "confidence": num(r.confidence, 0),
            "judge": r.judge_label or None,
            "cer": num(r.cer),
            "numbers": num(r.number_recall),
            "abstained": str(r.abstained) == "True",
            "confidently_wrong": str(r.confidently_wrong) == "True",
        })
    for lst in answers.values():
        lst.sort(key=lambda a: MODEL_ORDER.index(a["model"]) if a["model"] in MODEL_ORDER else 99)

    images = []
    for r in manifest.itertuples(index=False):
        if r.image_id not in answers or str(r.n_forwards) == "":
            continue                     # the site shows forwarded images only
        images.append({
            "id": r.image_id,
            "claim": r.claim_id,
            "lang": r.lang,
            "template": getattr(r, "template", "card"),
            "condition": r.condition,
            "forwards": int(r.n_forwards) if str(r.n_forwards) != "" else None,
            "w": int(r.width),
            "h": int(r.height),
            "src": f"img/{key}/" + web_copy(ROOT / r.path, img_dir),
            "answers": answers[r.image_id],
        })

    used = sorted({i["claim"] for i in images})
    data = {
        "set": key,
        "claims": [
            {"id": c, "topic": claims.at[c, "topic"], "en": claims.at[c, "english"], "hi": claims.at[c, "hindi"]}
            for c in used
        ],
        "images": images,
    }

    summary = pd.read_csv(cfg["results"] / "tables/summary.csv", keep_default_na=False)
    summary = summary[summary["system"].isin(["tesseract", "vlm"])]
    nfw = manifest.drop_duplicates("condition").set_index("condition")["n_forwards"]
    rows = []
    for r in summary.itertuples(index=False):
        if r.condition not in nfw.index:
            continue
        rows.append({
            "set": key,
            "model": DISPLAY.get(r.model, r.model),
            "lang": r.lang,
            "condition": r.condition,
            "forwards": int(nfw[r.condition]) if str(nfw[r.condition]) != "" else None,
            "n": int(float(r.n)),
            "cer": num(r.cer_mean),
            "numbers": num(r.number_recall),
            "claim": num(r.claim_correct),
            "conf_wrong": num(r.confidently_wrong_rate),
        })
    print(f"[{key}] {len(images)} images, {len(used)} claims, {len(rows)} summary rows")
    return data, rows


def summary() -> dict:
    """Everything the charts need, from results_final/ (made by final_results.py)."""
    out = {"model_order": MODEL_ORDER}
    st = json.loads((FINAL / "stats.json").read_text())
    out["stats"] = {"images": st["images"], "models": st["models"], "templates": st["templates"],
                    "answers": st["answers"], "cost": f"${st['cost_usd']:.2f}"}
    key = {"cer": "cer", "number_recall": "numbers", "claim_correct": "claim", "confidently_wrong": "conf_wrong"}
    rows = {}
    for r in pd.read_csv(FINAL / "curves.csv").itertuples(index=False):
        if r.metric not in key:
            continue
        d = rows.setdefault((r.model, r.lang, r.forwards), {"model": r.model, "lang": r.lang, "forwards": int(r.forwards)})
        d[key[r.metric]], d[key[r.metric] + "_lo"], d[key[r.metric] + "_hi"] = num(r.mean), num(r.lo), num(r.hi)
    out["curves"] = list(rows.values())
    # the board: reading error at 18 forwards, the paired gap, and confidently wrong at 22
    cur = pd.read_csv(FINAL / "curves.csv")
    gaps = pd.read_csv(FINAL / "gaps.csv")
    conf = pd.read_csv(FINAL / "confidence.csv").set_index(["model", "lang"])
    pick = lambda m, l, f, metric="cer": cur[(cur.model == m) & (cur.lang == l) & (cur.forwards == f) & (cur.metric == metric)].iloc[0]
    board = []
    for m in MODEL_ORDER:
        if m not in set(cur["model"]):
            continue
        g = gaps[(gaps.model == m) & (gaps.forwards == 18) & (gaps.metric == "cer")].iloc[0]
        row = {"model": m, "en18": num(pick(m, "en", 18)["mean"]), "hi18": num(pick(m, "hi", 18)["mean"]),
               "hi18_lo": num(pick(m, "hi", 18)["lo"]), "hi18_hi": num(pick(m, "hi", 18)["hi"]),
               "en18_lo": num(pick(m, "en", 18)["lo"]), "en18_hi": num(pick(m, "en", 18)["hi"]),
               "gap": num(g.hi_minus_en), "gap_lo": num(g.lo), "gap_hi": num(g.hi)}
        if (m, "hi") in conf.index:   # formatted here, the same way as in the write-up
            row["cw22"] = num(conf.loc[(m, "hi"), "cw22"])
            row["cw22_pct"] = f"{100 * conf.loc[(m, 'hi'), 'cw22']:.0f}%"
        board.append(row)
    out["board"] = board
    out["templates"] = [{"template": r.template, "lang": r.lang, "forwards": int(r.forwards), "cer": num(r.cer)}
                        for r in pd.read_csv(FINAL / "templates.csv").itertuples()]
    return out


def cards() -> list:
    """Copy the few plain cards into docs/img/cards; return their descriptions."""
    dest = SITE / "img/cards"
    dest.mkdir(parents=True, exist_ok=True)
    m = pd.concat([pd.read_csv(ROOT / "data/manifest.csv"), pd.read_csv(ROOT / "data/manifest_script.csv")])
    out = []
    for cid, lang, cond in CARDS:
        r = m[(m.claim_id == cid) & (m.lang == lang) & (m.condition == cond)].iloc[0]
        src = ROOT / r.path
        if src.exists():
            name = web_copy(src, dest)
        else:   # the card images are git-ignored; keep the web copies already in docs/
            have = sorted(dest.glob(Path(r.path).stem + ".*"))
            if not have:
                print(f"  card image missing ({src.relative_to(ROOT)}); render it with LITF_SET=plain / script")
                continue
            name = have[0].name
        out.append({"lang": lang, "forwards": 0 if cond == "clean" else int(cond[3:]), "w": int(r.width),
                    "src": "img/cards/" + name})
    return out


def main() -> None:
    claims = pd.read_csv(ROOT / "data/claims.csv", keep_default_na=False).set_index("id")
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    for key, cfg in SETS.items():
        out = build_set(key, cfg, claims)
        if out is not None:
            write_js(SITE / "data" / f"{key}.js", key, out[0])
    out = summary()
    out["cards"] = cards()
    write_js(SITE / "data/summary.js", "summary", out)
    size = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file())
    print(f"docs/ is {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
