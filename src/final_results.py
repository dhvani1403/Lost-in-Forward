"""
Final numbers for the site and the write-up, from the realistic set.

    python src/final_results.py       (after score.py)

Reads results_real/tables/item_scores.csv and data/manifest_real.csv and
writes results_final/:

    curves.csv       metric by model x language x forward count, with 95% CIs
    gaps.csv         Hindi minus English, paired by claim, with 95% CIs
    templates.csv    reading error by template x language x forward count
    confidence.csv   does a model's confidence say when it has misread?
    checks.csv       the Hindi-English gap at 18 forwards under other choices
    error_types.csv  what kind of mistake a partial misreading is
    stats.json       counts and cost
    numbers.json     every number quoted in the write-up

Unit of analysis: the claim. Each of the 40 claims appears in 3 of the 6
templates, so a claim's value at one forward count is the mean over its 3
images. Intervals are percentile bootstraps over claims (2,000 resamples,
seed 42). English and Hindi are resampled together, so the Hindi - English
gap has its own paired interval.
"""
import json
import re
import unicodedata

import numpy as np
import pandas as pd

import config as C
import score as S

OUT = C.ROOT / "results_final"
B = 2000
STEPS = [0, 14, 18, 22]
GOOD_READ = 0.05     # CER at or below this = the text was read correctly
READ_WELL = 0.10     # CER at or below this = "read well" (used for the share of images read well)
TEMPLATES = ["notice", "news_card", "good_morning", "photo_post", "social_post", "chat"]
METRICS = ["cer", "read_well", "number_recall", "claim_correct", "confidently_wrong", "abstained", "confidence"]


def load():
    d = pd.read_csv(C.RESULTS / "tables" / "item_scores.csv", low_memory=False)
    d = d.merge(pd.read_csv(C.MANIFEST_CSV)[["image_id", "template"]], on="image_id", how="left")
    d = d[d["system"].isin(["vlm", "tesseract"])].copy()
    d["n_forwards"] = d["n_forwards"].astype(int)
    d["model_name"] = d["model"].map(C.short_name)
    d["read_well"] = (d["cer"] <= READ_WELL).astype(float)
    for c in ("abstained", "confidently_wrong"):
        d[c] = d[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    d.loc[d["system"] == "tesseract", ["claim_correct", "confidently_wrong", "abstained", "confidence"]] = np.nan
    return d


def per_claim(d, metric, claims):
    """claims x forward-count matrix: mean over each claim's templates."""
    return d.pivot_table(index="claim_id", columns="n_forwards", values=metric, aggfunc="mean") \
            .reindex(index=claims, columns=STEPS).to_numpy(float)


def boot(M, idx):
    """Point estimate and 95% interval of the column means of M, claims resampled by idx."""
    point = np.nanmean(M, axis=0)
    bm = np.nanmean(M[idx], axis=1)
    lo, hi = np.nanpercentile(bm, [2.5, 97.5], axis=0)
    return point, lo, hi


def auroc(score, positive):
    """Probability that a random misread answer has a higher score than a random good one (ties count half)."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    pos, neg = score[positive], score[~positive]
    if not len(pos) or not len(neg):
        return np.nan
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def strict_cer(truth, hyp):
    """CER without the Hindi spelling-variant normalisation (nukta and chandrabindu kept)."""
    norm = lambda t: "".join(ch for ch in unicodedata.normalize("NFC", str(t or "")).lower()
                             if unicodedata.category(ch)[0] in "LMN")
    r, h = norm(truth), norm(hyp)
    return min(1.0, S.edits_within(r, h) / len(r)) if h else 1.0


def script_share(text, lang):
    letters = [ch for ch in str(text) if ch.isalpha()]
    if not letters:
        return 0.0
    if lang == "hi":
        return sum("ऀ" <= ch <= "ॿ" for ch in letters) / len(letters)
    return sum(ch.isascii() for ch in letters) / len(letters)


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    d = load()
    claims = sorted(d["claim_id"].unique())
    idx = rng.integers(0, len(claims), size=(B, len(claims)))    # shared by every model and language
    models = [m for m in ["Tesseract", "Gemma 3 27B", "Qwen3-VL 30B", "Gemini 3.5 Flash-Lite", "Claude Haiku 5.5"]
              if m in set(d["model_name"])]
    vlm = d[d["system"] == "vlm"]
    vlm_models = [m for m in models if m != "Tesseract"]
    N = {}  # numbers for the write-up

    # --- curves and paired gaps -------------------------------------------------
    curves, gaps = [], []
    for model in models:
        dm = d[d["model_name"] == model]
        for metric in METRICS:
            if dm[metric].isna().all():
                continue
            mats = {}
            for lang in ("en", "hi"):
                M = per_claim(dm[dm["lang"] == lang], metric, claims)
                mats[lang] = M
                p, lo, hi = boot(M, idx)
                for f, a, b, c in zip(STEPS, p, lo, hi):
                    curves.append({"model": model, "lang": lang, "forwards": f, "metric": metric,
                                   "mean": a, "lo": b, "hi": c})
            p, lo, hi = boot(mats["hi"] - mats["en"], idx)
            for f, a, b, c in zip(STEPS, p, lo, hi):
                gaps.append({"model": model, "forwards": f, "metric": metric, "hi_minus_en": a, "lo": b, "hi": c})
    curves, gaps = pd.DataFrame(curves), pd.DataFrame(gaps)
    curves.to_csv(OUT / "curves.csv", index=False, float_format="%.4f")
    gaps.to_csv(OUT / "gaps.csv", index=False, float_format="%.4f")

    # --- templates (mean of the vision models, per claim) ---------------------------
    trows = []
    for (tpl, lang, f), g in vlm.groupby(["template", "lang", "n_forwards"]):
        v = g.groupby("claim_id")["cer"].mean().to_numpy(float)
        bm = v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1)
        trows.append({"template": tpl, "lang": lang, "forwards": int(f), "n_claims": len(v), "cer": v.mean(),
                      "lo": np.percentile(bm, 2.5), "hi": np.percentile(bm, 97.5)})
    templates = pd.DataFrame(trows)
    templates.to_csv(OUT / "templates.csv", index=False, float_format="%.4f")

    # --- confidence -------------------------------------------------------------
    crows = []
    for model in vlm_models:
        for lang in ("en", "hi"):
            every = vlm[(vlm["model_name"] == model) & (vlm["lang"] == lang)]
            g = every[every["confidence"].notna()]
            bad = g["cer"] > C.BAD_CER
            # share of ALL images at that forward count (an abstention counts as not confidently wrong)
            cw = lambda f: every.loc[every["n_forwards"] == f, "confidently_wrong"].mean()
            crows.append({"model": model, "lang": lang, "n": len(g), "n_misread": int(bad.sum()),
                          "auroc": auroc(100 - g["confidence"], bad),
                          "conf_misread": g.loc[bad, "confidence"].mean(), "conf_good": g.loc[~bad, "confidence"].mean(),
                          "cw18": cw(18), "cw22": cw(22)})
    conf = pd.DataFrame(crows)
    conf.to_csv(OUT / "confidence.csv", index=False, float_format="%.4f")

    # --- checks: the Hindi - English CER gap at 18 forwards under other choices ---
    claims_df = pd.read_csv(C.CLAIMS_CSV).set_index("id")
    truth = [claims_df.loc[c, C.LANG_COLUMN[l]] for c, l in zip(d["claim_id"], d["lang"])]
    d["cer_strict"] = [strict_cer(t, h) for t, h in zip(truth, d["pred_text"].fillna(""))]
    en_len = claims_df["english"].str.len()
    long_claims = set(en_len[en_len > en_len.median()].index)
    variants = {
        "baseline": lambda x: x,
        "strict_cer": lambda x: x.assign(cer=x["cer_strict"]),
        "no_repair": lambda x: x[(x["system"] == "tesseract") | (x["repaired"] != True)],  # noqa: E712
        "health": lambda x: x[x["claim_id"].str.startswith("H")],
        "money": lambda x: x[x["claim_id"].str.startswith("M")],
        "long": lambda x: x[x["claim_id"].isin(long_claims)],
        "short": lambda x: x[~x["claim_id"].isin(long_claims)],
        **{f"only_{t}": (lambda t: lambda x: x[x["template"] == t])(t) for t in TEMPLATES},
    }
    krows = []
    for model in models:
        dm = d[(d["model_name"] == model) & (d["n_forwards"] == 18)]
        for name, fn in variants.items():
            x = fn(dm)
            p = x.pivot_table(index="claim_id", columns="lang", values="cer", aggfunc="mean").dropna()
            diff = (p["hi"] - p["en"]).to_numpy(float)
            bm = diff[rng.integers(0, len(diff), size=(B, len(diff)))].mean(axis=1)
            krows.append({"model": model, "check": name, "n_claims": len(diff), "hi_minus_en": diff.mean(),
                          "lo": np.percentile(bm, 2.5), "hi": np.percentile(bm, 97.5)})
    checks = pd.DataFrame(krows)
    checks.to_csv(OUT / "checks.csv", index=False, float_format="%.4f")

    # --- what partial misreadings look like ---------------------------------------
    band = vlm[(vlm["cer"] > 0.05) & (vlm["cer"] <= 0.6)].copy()
    band["share"] = [script_share(p, l) for p, l in zip(band["pred_text"], band["lang"])]
    band["kind"] = np.where(band["share"] < 0.5, "wrong_script",
                            np.where((band["cer"] <= 0.2) & (band["number_recall"] < 1), "number_error", "substitution"))
    et = band.groupby(["lang", "kind"]).size().unstack(fill_value=0)
    et.to_csv(OUT / "error_types.csv")

    # --- seeing vs understanding -------------------------------------------------------
    judged = vlm[vlm["judge_label"].isin(["correct", "partly", "wrong"])]
    good = judged[judged["cer"] <= GOOD_READ]
    N["NGoodRead"] = f"{len(good):,}"
    N["WrongGivenGood"] = int((good["judge_label"] == "wrong").sum())
    # numbers: among English answers at 18 forwards that read the words correctly, how many lost a number?
    e18 = vlm[(vlm["lang"] == "en") & (vlm["n_forwards"] == 18) & (vlm["cer"] <= GOOD_READ)]
    N["NEnGoodEighteen"] = len(e18)
    N["EnNumLostEighteen"] = f"{100 * (e18['number_recall'] < 1).mean():.0f}"
    nr = vlm.groupby(["lang", "n_forwards"])["number_recall"].mean()
    N["NumEnEighteen"], N["NumHiEighteen"] = f"{100 * nr[('en', 18)]:.0f}", f"{100 * nr[('hi', 18)]:.0f}"
    N["NumEnTwentyTwo"], N["NumHiTwentyTwo"] = f"{100 * nr[('en', 22)]:.0f}", f"{100 * nr[('hi', 22)]:.0f}"
    for lang, key in (("hi", "Hi"), ("en", "En")):
        N[f"GoodCorrect{key}"] = f"{100 * (good.loc[good['lang'] == lang, 'judge_label'] == 'correct').mean():.0f}"
    N["PartlyGivenGoodPct"] = f"{100 * (good['judge_label'] == 'partly').mean():.0f}"

    # --- counts and cost -------------------------------------------------------------
    cost, n_answers, n_judged = 0.0, 0, 0
    for f in (C.RAW / "vlm").glob("*/*.json"):
        rec = json.loads(f.read_text(encoding="utf-8"))
        cost += rec.get("cost_usd") or 0
        n_answers += bool(rec.get("ok"))
    for f in [*(C.RAW / "judge").glob("*/*/*.json"), *(C.RAW / "judge_second").glob("*/*/*.json")]:
        rec = json.loads(f.read_text(encoding="utf-8"))
        cost += rec.get("cost_usd") or 0
        n_judged += 1
    stats = {"images": len(pd.read_csv(C.MANIFEST_CSV)), "models": len(vlm_models), "systems": len(models),
             "languages": 2, "templates": len(TEMPLATES), "claims": len(claims), "answers": n_answers,
             "judged": n_judged, "cost_usd": round(cost, 2)}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))

    # --- numbers for the write-up ---------------------------------------------------------
    def cv(model, lang, f, metric="cer"):
        r = curves[(curves["model"] == model) & (curves["lang"] == lang) & (curves["forwards"] == f) & (curves["metric"] == metric)]
        return float(r["mean"].iloc[0])

    pct = lambda v: f"{100 * v:.0f}"
    pct1 = lambda v: f"{100 * v:.1f}"
    N.update({"NImages": f"{stats['images']:,}", "NClaims": stats["claims"], "NAnswers": f"{stats['answers']:,}",
              "NJudged": f"{stats['judged']:,}", "Cost": f"{stats['cost_usd']:.2f}"})
    v = lambda lang, f: [cv(m, lang, f) for m in vlm_models]
    N["CleanMax"] = pct1(max(v("en", 0) + v("hi", 0)))
    N["EnEighteenMax"] = pct1(max(v("en", 18)))
    N["HiEighteenMin"], N["HiEighteenMax"] = pct(min(v("hi", 18))), pct(max(v("hi", 18)))
    N["HiFourteenMax"] = pct(max(v("hi", 14)))
    N["EnTwentyTwoMin"], N["EnTwentyTwoMax"] = pct(min(v("en", 22))), pct(max(v("en", 22)))
    N["HiTwentyTwoMin"], N["HiTwentyTwoMax"] = pct(min(v("hi", 22))), pct(max(v("hi", 22)))
    rw = lambda m, l, f: pct(cv(m, l, f, "read_well"))
    for m, k in [("Gemma 3 27B", "Gemma"), ("Qwen3-VL 30B", "Qwen"), ("Gemini 3.5 Flash-Lite", "Gemini"), ("Claude Haiku 5.5", "Haiku")]:
        N[f"ReadWell{k}EnEighteen"], N[f"ReadWell{k}HiEighteen"] = rw(m, "en", 18), rw(m, "hi", 18)
        N[f"Claim{k}EnEighteen"] = pct(cv(m, "en", 18, "claim_correct"))
        N[f"Claim{k}HiEighteen"] = pct(cv(m, "hi", 18, "claim_correct"))
        r = conf[(conf["model"] == m) & (conf["lang"] == "hi")].iloc[0]
        N[f"CW{k}HiTwentyTwo"], N[f"CW{k}HiEighteen"] = pct(r["cw22"]), pct(r["cw18"])
        N[f"AU{k}Hi"] = f"{r['auroc']:.2f}"
        N[f"ConfMis{k}Hi"] = f"{r['conf_misread']:.0f}"
        N[f"CW{k}EnTwentyTwo"] = pct(conf[(conf["model"] == m) & (conf["lang"] == "en")].iloc[0]["cw22"])
        g = gaps[(gaps["model"] == m) & (gaps["forwards"] == 18) & (gaps["metric"] == "cer")].iloc[0]
        N[f"Gap{k}Eighteen"] = pct(g["hi_minus_en"])
    N["TessEnClean"], N["TessEnFourteen"] = pct(cv("Tesseract", "en", 0)), pct(cv("Tesseract", "en", 14))
    N["TessHiClean"], N["TessHiFourteen"] = pct(cv("Tesseract", "hi", 0)), pct(cv("Tesseract", "hi", 14))
    tv = lambda t, l, f: float(templates[(templates["template"] == t) & (templates["lang"] == l) & (templates["forwards"] == f)]["cer"].iloc[0])
    hi18 = {t: tv(t, "hi", 18) for t in TEMPLATES}
    N["TplHiEighteenMin"], N["TplHiEighteenMax"] = pct(min(hi18.values())), pct(max(hi18.values()))
    N["TplChatHiEighteen"], N["TplNoticeHiEighteen"] = pct(hi18["chat"]), pct(hi18["notice"])
    N["TplSocialHiEighteen"] = pct(hi18["social_post"])
    N["TplEnEighteenMax"] = pct(max(tv(t, "en", 18) for t in TEMPLATES))
    N["TplChatEnTwentyTwo"], N["TplNoticeEnTwentyTwo"] = pct(tv("chat", "en", 22)), pct(tv("notice", "en", 22))
    au = [float(conf[(conf["model"] == m) & (conf["lang"] == "hi")]["auroc"].iloc[0]) for m in ("Gemini 3.5 Flash-Lite", "Claude Haiku 5.5")]
    N["AUROCGoodMin"] = f"{min(au):.2f}"
    k = checks[(checks["model"] != "Tesseract")]
    N["ChecksAllPositive"] = bool((k["lo"] > 0).all())
    N["ChecksMinGap"] = pct(k["hi_minus_en"].min())
    N["ChecksMinWhere"] = "{model}, {check}".format(**k.loc[k["hi_minus_en"].idxmin()].to_dict())
    N["SubstHi"] = int(et.loc["hi"].get("substitution", 0))
    N["TotalHi"] = int(et.loc["hi"].sum())
    N["NumErrHi"], N["NumErrEn"] = int(et.loc["hi"].get("number_error", 0)), int(et.loc["en"].get("number_error", 0))
    N["TotalEn"] = int(et.loc["en"].sum())
    for m, key in [("Gemini 3.5 Flash-Lite", "Gemini"), ("Claude Haiku 5.5", "Haiku"), ("Gemma 3 27B", "Gemma"), ("Qwen3-VL 30B", "Qwen")]:
        N[f"Abstain{key}HiTwentyTwo"] = pct(cv(m, "hi", 22, "abstained"))
    base = k[k["check"] == "baseline"].set_index("model")["hi_minus_en"]
    for name, key in (("strict_cer", "Strict"), ("no_repair", "NoRepair")):
        dev = (k[k["check"] == name].set_index("model")["hi_minus_en"] - base).abs().max()
        N[f"{key}MaxDev"] = f"{100 * dev:.1f}"
    gm = k[(k["model"] == "Gemini 3.5 Flash-Lite") & k["check"].isin(["only_notice", "only_news_card", "only_good_morning", "only_photo_post"])]
    N["GeminiFourTplMax"] = f"{100 * gm['hi_minus_en'].max():.1f}"
    N["NUnparsed"] = int((vlm["parse_ok"] != True).sum())  # noqa: E712
    agree = C.TABLES / "judge_second_agreement.csv"     # from `judge.py second`
    if agree.exists():
        a = pd.read_csv(agree).iloc[0]
        N["JudgeN"], N["JudgeAgreeBin"] = int(a["n_items"]), f"{100 * a['agreement_binary']:.0f}"
        N["JudgeKappaBin"], N["JudgeAgree3"] = f"{a['kappa_binary']:.2f}", f"{100 * a['agreement_3way']:.0f}"
    N["NModelsWord"] = ["zero", "one", "two", "three", "four", "five"][len(vlm_models)]
    lens = {l: claims_df[C.LANG_COLUMN[l]].str.len().mean() for l in ("en", "hi")}
    N["LenEn"], N["LenHi"] = f"{lens['en']:.0f}", f"{lens['hi']:.0f}"
    (OUT / "numbers.json").write_text(json.dumps(N, indent=2, ensure_ascii=False))

    print(json.dumps(stats))
    print(curves[curves["metric"] == "cer"].pivot_table(index="model", columns=["lang", "forwards"], values="mean").round(3).to_string())
    print(gaps[gaps["metric"] == "cer"].pivot_table(index="model", columns="forwards", values=["hi_minus_en", "lo", "hi"]).round(3).to_string())
    print(conf.round(3).to_string())
    print(checks.pivot_table(index="check", columns="model", values="hi_minus_en").round(3).to_string())
    print(checks[checks["lo"] <= 0].to_string())
    print(et.to_string())


if __name__ == "__main__":
    main()
