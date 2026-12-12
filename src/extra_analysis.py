"""
Two further analyses of the saved answers (no new model calls):

1. Letter size. "18 forwards" depends on how large the text was to begin with.
   A measure that carries over to other images is the size of the letters when
   the model sees them: the claim's font size at 1080 px, scaled by the current
   width. For each system and language a logistic curve of "read well"
   (CER <= 10%) on log2(letter size) gives the size at which half the images
   are still read well, and the Hindi / English ratio of those sizes.
   The curve is fitted on the forwarded images. The originals are far above the
   threshold, and the few that are misread fail for reasons other than size.
   Tesseract is left out: it misreads up to half of the originals in some
   formats and reads nothing below 14 px, so it has no clean threshold here.

2. Confidence as a filter. If a pipeline keeps only answers with confidence at
   or above a threshold, how many answers does it keep and how many of the kept
   ones are wrong?

    python src/extra_analysis.py     (after score.py; also reads results_final/upscale.csv if present)

Writes results_final/letter_size.csv, letter_size_cells.csv, letter_size_fits.json,
confidence_filter.csv and extra_numbers.json (numbers quoted in the write-up).
"""
import json

import numpy as np
import pandas as pd

import config as C

FINAL = C.ROOT / "results_final"
N_BOOT = 1000
GOOD_CER = 0.10
MODELS = ["Tesseract", "Gemma 3 27B", "Qwen3-VL 30B", "Gemini 3.5 Flash-Lite", "Claude Haiku 5.5"]
KEY = {"Gemma 3 27B": "Gemma", "Qwen3-VL 30B": "Qwen", "Gemini 3.5 Flash-Lite": "Gemini",
       "Claude Haiku 5.5": "Haiku", "Tesseract": "Tess"}


def items() -> pd.DataFrame:
    s = pd.read_csv(C.TABLES / "item_scores.csv")
    m = pd.read_csv(C.MANIFEST_CSV)[["image_id", "width", "font_size", "template"]]
    d = s.merge(m, on="image_id")
    d["model"] = d["model"].map(lambda x: C.DISPLAY_NAMES.get(x, "Tesseract" if x == "tesseract" else x))
    d["px"] = d["font_size"] * d["width"] / 1080      # letter size in the image the model received
    d["good"] = (d["cer"] <= GOOD_CER).astype(float)
    return d


def logit_fit(x, y, steps=40):
    """Logistic regression y ~ a + b*x by Newton steps; a small ridge keeps it stable when the data separate."""
    X = np.column_stack([np.ones_like(x), x])
    w = np.zeros(2)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        grad = X.T @ (y - p) - 1e-3 * w
        hess = (X * (p * (1 - p))[:, None]).T @ X + 1e-3 * np.eye(2)
        w = w + np.linalg.solve(hess, grad)
    return w


def half_size(g, with_originals=False):
    """Letter size (px) at which half the images are read well, and the fitted curve."""
    if not with_originals:
        g = g[g["n_forwards"] > 0]
    w = logit_fit(np.log2(g["px"].to_numpy()), g["good"].to_numpy())
    return 2 ** (-w[0] / w[1]), w


def letter_size(d):
    rng = np.random.default_rng(C.SEED)
    claims = sorted(d["claim_id"].unique())
    by_claim = {c: g for c, g in d.groupby("claim_id")}
    boots = [pd.concat([by_claim[c] for c in rng.choice(claims, len(claims))]) for _ in range(N_BOOT)]
    rows, fits = [], {}
    for model in MODELS[1:]:
        pick = lambda x, lang: x[(x["model"] == model) & (x["lang"] == lang)]
        size, boot = {}, {}
        for lang in ("en", "hi"):
            size[lang], w = half_size(pick(d, lang))
            boot[lang] = np.array([half_size(pick(b, lang))[0] for b in boots])
            fits[f"{model}|{lang}"] = w.tolist()
        ratio = boot["hi"] / boot["en"]
        rows.append({"model": model, "en_px": size["en"], "en_lo": np.percentile(boot["en"], 2.5),
                     "en_hi": np.percentile(boot["en"], 97.5), "hi_px": size["hi"],
                     "hi_lo": np.percentile(boot["hi"], 2.5), "hi_hi": np.percentile(boot["hi"], 97.5),
                     "ratio": size["hi"] / size["en"], "ratio_lo": np.percentile(ratio, 2.5),
                     "ratio_hi": np.percentile(ratio, 97.5),
                     # sensitivity: the same ratio when the originals are included in the fit
                     "ratio_with_originals": half_size(pick(d, "hi"), True)[0] / half_size(pick(d, "en"), True)[0]})
    out = pd.DataFrame(rows)
    out.to_csv(FINAL / "letter_size.csv", index=False, float_format="%.3f")
    (FINAL / "letter_size_fits.json").write_text(json.dumps(fits, indent=1))
    cells = (d.groupby(["model", "lang", "template", "n_forwards"])
               .agg(px=("px", "mean"), read_well=("good", "mean"), cer=("cer", "mean"), n=("cer", "size")).reset_index())
    cells.to_csv(FINAL / "letter_size_cells.csv", index=False, float_format="%.4f")
    return out


def confidence_filter(d):
    """Degraded images only (14, 18 and 22 forwards): keep answers with confidence >= threshold."""
    r = d[(d["system"] == "vlm") & (d["n_forwards"] > 0)].copy()
    r["conf"] = r["confidence"].fillna(0)             # no usable answer = not confident
    r["wrong"] = ((r["cer"] > C.BAD_CER) | (r["judge_label"] == "wrong")).astype(float)
    rows = []
    for model in MODELS[1:]:
        for lang in ("en", "hi"):
            g = r[(r["model"] == model) & (r["lang"] == lang)]
            for thr in (80, 90, 95):
                kept = g[g["conf"] >= thr]
                rows.append({"model": model, "lang": lang, "threshold": thr, "n": len(g),
                             "kept": len(kept) / len(g),
                             "wrong_among_kept": kept["wrong"].mean() if len(kept) else np.nan,
                             "wrong_overall": g["wrong"].mean()})
    out = pd.DataFrame(rows)
    out.to_csv(FINAL / "confidence_filter.csv", index=False, float_format="%.4f")
    return out


def numbers(size, filt):
    vlm = size
    chat_font = 42                                     # claim text in the chat screenshot, at 1080 px wide
    width = lambda px: int(round(px / chat_font * 1080, -1))
    n = {"SizeRatioMin": f"{vlm['ratio'].min():.1f}", "SizeRatioMax": f"{vlm['ratio'].max():.1f}",
         "SizeEnMin": f"{vlm['en_px'].min():.0f}", "SizeEnMax": f"{vlm['en_px'].max():.0f}",
         "SizeHiMin": f"{vlm['hi_px'].min():.0f}", "SizeHiMax": f"{vlm['hi_px'].max():.0f}",
         "SizeRatioOrigMax": f"{(vlm['ratio_with_originals'] - vlm['ratio']).abs().max():.1f}",
         "ChatHiWidthMin": width(vlm["hi_px"].min()), "ChatHiWidthMax": width(vlm["hi_px"].max()),
         "ChatEnWidthMin": width(vlm["en_px"].min()), "ChatEnWidthMax": width(vlm["en_px"].max()),
         "FilterN": int(filt["n"].iloc[0])}
    f = filt.set_index(["model", "lang", "threshold"])
    for model, k in KEY.items():
        if model == "Tesseract":
            continue
        for thr in (80, 95):
            row = f.loc[(model, "hi", thr)]
            n[f"Kept{k}Hi{thr}"] = f"{100 * row.kept:.0f}"
            n[f"KeptWrong{k}Hi{thr}"] = f"{100 * row.wrong_among_kept:.0f}"
    up_csv = FINAL / "upscale.csv"
    if up_csv.exists():
        up = pd.read_csv(up_csv)
        for _, row in up.iterrows():
            k = KEY[row["model"]]
            n[f"Up{k}Before"] = f"{100 * row.cer_orig:.0f}"
            n[f"Up{k}After"] = f"{100 * row.cer_up:.0f}"
            n[f"Up{k}WellBefore"] = f"{100 * row.read_well_orig:.0f}"
            n[f"Up{k}WellAfter"] = f"{100 * row.read_well_up:.0f}"
        n["UpN"] = int(up["n_images"].iloc[0])
        n["UpCost"] = f"{up['cost_usd'].sum():.2f}"
    (FINAL / "extra_numbers.json").write_text(json.dumps(n, indent=1))
    return n


def main():
    d = items()
    size = letter_size(d)
    filt = confidence_filter(d)
    pd.set_option("display.width", 200)
    print(size.round(2).to_string(index=False))
    print(filt[filt["threshold"] == 80].round(3).to_string(index=False))
    print(numbers(size, filt))


if __name__ == "__main__":
    main()
