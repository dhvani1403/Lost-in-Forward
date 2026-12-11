"""
Step 5: turn raw answers into numbers.

Builds one row per (system, model, image) in results/tables/item_scores.csv,
and averages per system x model x language x condition in
results/tables/summary.csv.

Systems:
  tesseract  Tesseract alone (reading only, no claim)
  vlm        a vision model looking at the image (end-to-end)
  twostage   Tesseract's text given to the same model, text only

Metrics per item:
  cer               character error rate of the transcription vs the true text
                    (after normalisation, see normalise()); 0 = perfect, 1 = nothing right.
                    Capped at 1 because a model that invents a long text can exceed 1.
  number_recall     share of the numbers in the true text (2, 1,50,000, 9:30 ...) that
                    appear in the transcription. Numbers carry most of a forward's harm.
  script_ok         for Hindi: did the model answer in Devanagari, or translate/transliterate?
  judge_label       correct / partly / wrong from judge.py, or no_claim
  abstained         model said readable = "no" or returned nothing
  confidently_wrong confidence >= 80 AND (CER > 0.3 OR claim judged wrong)
                    (for twostage only the claim counts, since the CER belongs to Tesseract)

Run:  python src/score.py
"""
import json
import re
import unicodedata

import jiwer
import pandas as pd

import config as C
import openrouter as OR

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९૦૧૨૩૪૫૬૭૮૯", "01234567890123456789")   # Devanagari and Gujarati digits
NUKTA, CHANDRABINDU, ANUSVARA = "़", "ँ", "ं"


def normalise(text: str) -> str:
    """
    Make transcriptions comparable before computing CER:
      1. Unicode NFC, so the same Hindi letter typed two ways (e.g. ज़ as one
         code point, or ज + nukta) counts as the same.
      2. Devanagari digits -> 0-9 (both are correct ways to write a number).
      3. Lowercase (does nothing to Hindi).
      4. Two Hindi spelling variants that are both accepted in everyday
         writing are treated as the same:
           - the nukta dot is dropped (मरीज़ = मरीज, फ़्री = फ्री)
           - chandrabindu becomes anusvara (गँवा = गंवा)
         Models switch between these freely; counting them would make Hindi
         look worse for a reason that has nothing to do with reading.
      5. Keep only letters, vowel signs/marks and digits: drop punctuation,
         symbols (₹, %) and all spaces/line breaks, so line wrapping and
         punctuation style do not count as reading errors.
    """
    text = unicodedata.normalize("NFC", text or "").translate(DEVANAGARI_DIGITS).lower()
    text = unicodedata.normalize("NFD", text)            # split precomposed nukta letters (ज़ -> ज + ़)
    text = text.replace(NUKTA, "").replace(CHANDRABINDU, ANUSVARA)
    text = unicodedata.normalize("NFC", text)
    return "".join(ch for ch in text if unicodedata.category(ch)[0] in "LMN")


def edits_within(ref: str, hyp: str) -> int:
    """
    Fewest character edits to turn ref into SOME stretch of hyp: whatever the
    model wrote before or after the claim costs nothing. Used for the realistic
    set, where the image also contains labels such as "BREAKING NEWS" or a chat
    app's clock and group name, which a model is right to transcribe.
    (Standard edit-distance table, except that the claim may start and end
    anywhere in hyp.)
    """
    prev = [0] * (len(hyp) + 1)               # starting anywhere in hyp is free
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1,          # claim character missing
                         cur[j - 1] + 1,       # extra character inside the claim
                         prev[j - 1] + (r != h))
        prev = cur
    return min(prev)                          # ending anywhere in hyp is free


def cer(truth: str, hypothesis: str) -> float:
    ref, hyp = normalise(truth), normalise(hypothesis)
    if not hyp:
        return 1.0                       # read nothing: every character missed
    if C.SET == "real":
        return min(1.0, edits_within(ref, hyp) / len(ref))
    return min(1.0, jiwer.cer(ref, hyp))


NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


def numbers_in(text: str) -> list[str]:
    """'₹1,50,000 at 9:30' -> ['150000', '930']; separators removed so 1,50,000 == 150,000."""
    text = (text or "").translate(DEVANAGARI_DIGITS)
    return [re.sub(r"[.,:]", "", n) for n in NUMBER.findall(text)]


def number_recall(truth: str, hypothesis: str):
    wanted = numbers_in(truth)
    if not wanted:
        return None
    found = numbers_in(hypothesis)
    return sum(n in found for n in wanted) / len(wanted)


SCRIPT_RANGE = {"hi": ("ऀ", "ॿ"), "gu": ("\u0a80", "\u0aff")}


def devanagari_share(text: str, lang: str = "hi") -> float:
    """Share of letters in the language's own Indic script (Devanagari, or Gujarati for gu)."""
    lo, hi = SCRIPT_RANGE.get(lang, SCRIPT_RANGE["hi"])
    letters = [ch for ch in text if unicodedata.category(ch)[0] == "L"]
    if not letters:
        return 0.0
    return sum(lo <= ch <= hi for ch in letters) / len(letters)


# ---------------------------------------------------------------------------
def load_model_answers():
    rows = []
    for system in ("vlm", "twostage"):
        for f in sorted((C.RAW / system).glob("*/*.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            if not rec.get("ok"):
                continue                 # failed API call: not an answer, retried later
            a, repaired = OR.answer_of(rec)
            a = a or {}
            rows.append({"system": system, "model": rec["model"], "image_id": rec["image_id"],
                         "parse_ok": rec.get("parse_ok", False) or repaired, "repaired": repaired,
                         "pred_text": a.get("text", ""),
                         "claim": a.get("claim", ""), "confidence": a.get("confidence"),
                         "readable": a.get("readable", ""), "cost_usd": rec.get("cost_usd")})
    return pd.DataFrame(rows, columns=["system", "model", "image_id", "parse_ok", "repaired", "pred_text",
                                       "claim", "confidence", "readable", "cost_usd"])


def load_judge_labels():
    rows = []
    for f in (C.RAW / "judge").glob("*/*/*.json"):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("ok"):
            rows.append({"system": rec["system"], "model": rec["model"],
                         "image_id": rec["image_id"], "judge_label": rec["label"]})
    return pd.DataFrame(rows, columns=["system", "model", "image_id", "judge_label"])


def build_items() -> pd.DataFrame:
    manifest = pd.read_csv(C.MANIFEST_CSV, keep_default_na=False)
    claims = pd.read_csv(C.CLAIMS_CSV, keep_default_na=False).set_index("id")

    tess = pd.read_csv(C.RAW / "tesseract.csv", keep_default_na=False)
    tess = pd.DataFrame({"system": "tesseract", "model": "tesseract", "image_id": tess["image_id"],
                         "parse_ok": True, "pred_text": tess["text"]})
    answers = load_model_answers()
    # Ignore answers that are not part of the current design (e.g. pilot images
    # that the final realistic set no longer contains, or a model dropped from the list).
    answers = answers[answers["image_id"].isin(manifest["image_id"]) & answers["model"].isin(C.VISION_MODELS)]
    # The two-stage system's reading IS Tesseract's reading (also for repaired replies).
    two = answers["system"] == "twostage"
    answers.loc[two, "pred_text"] = answers.loc[two, "image_id"].map(tess.set_index("image_id")["pred_text"])
    items = pd.concat([tess, answers], ignore_index=True) if len(answers) else tess.reindex(
        columns=answers.columns)
    items["confidence"] = pd.to_numeric(items["confidence"], errors="coerce")
    items["cost_usd"] = pd.to_numeric(items["cost_usd"], errors="coerce")

    items = items.merge(load_judge_labels(), on=["system", "model", "image_id"], how="left")
    items = items.merge(manifest[["image_id", "claim_id", "topic", "lang", "condition", "n_forwards"]],
                        on="image_id", how="left")
    truth = [claims.loc[c, C.LANG_COLUMN[l]] for c, l in zip(items["claim_id"], items["lang"])]

    items["cer"] = [cer(t, p) for t, p in zip(truth, items["pred_text"].fillna(""))]
    items["number_recall"] = [number_recall(t, p) for t, p in zip(truth, items["pred_text"].fillna(""))]
    items["script_ok"] = [
        (devanagari_share(p, l) >= 0.5) if l in SCRIPT_RANGE else (devanagari_share(p) < 0.5) if p else None
        for p, l in zip(items["pred_text"].fillna(""), items["lang"])]

    is_model = items["system"] != "tesseract"
    no_claim = items["claim"].fillna("").str.strip() == ""
    items.loc[is_model & no_claim, "judge_label"] = "no_claim"
    items["claim_correct"] = (items["judge_label"] == "correct").astype(float)
    items["claim_correct_or_partly"] = items["judge_label"].isin(["correct", "partly"]).astype(float)
    # Answers that have a claim but were not judged yet stay empty instead of counting as wrong.
    not_judged = is_model & items["judge_label"].isna()
    items.loc[~is_model | not_judged, ["claim_correct", "claim_correct_or_partly"]] = None

    items["abstained"] = None
    items.loc[is_model, "abstained"] = (
        (items["readable"] == "no") | ((items["pred_text"].fillna("") == "") & no_claim))[is_model]

    confident = items["confidence"].fillna(-1) >= C.CONFIDENT
    claim_wrong = items["judge_label"] == "wrong"
    bad_read = items["cer"] > C.BAD_CER
    items["confidently_wrong"] = None
    vlm, two = items["system"] == "vlm", items["system"] == "twostage"
    items.loc[vlm, "confidently_wrong"] = (confident & (bad_read | claim_wrong))[vlm]
    items.loc[two, "confidently_wrong"] = (confident & claim_wrong)[two]
    for col in ("abstained", "confidently_wrong", "script_ok"):
        items[col] = items[col].astype(float)
    return items


def summarise(items: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        return pd.Series({
            "n": len(g),
            "cer_mean": g["cer"].mean(),
            "cer_median": g["cer"].median(),
            "number_recall": g["number_recall"].mean(),
            "claim_correct": g["claim_correct"].mean(),
            "claim_correct_or_partly": g["claim_correct_or_partly"].mean(),
            "n_judged": g["claim_correct"].notna().sum(),
            "abstain_rate": g["abstained"].mean(),
            "confidently_wrong_rate": g["confidently_wrong"].mean(),
            "mean_confidence": g["confidence"].mean() if "confidence" in g else None,
            "script_ok_rate": g["script_ok"].mean(),
            "format_error_rate": 1 - g["parse_ok"].astype(float).mean(),
            "cost_usd": g["cost_usd"].sum() if "cost_usd" in g else 0,
        })

    keys = ["system", "model", "lang"]
    by_cond = items.groupby(keys + ["condition"]).apply(agg, include_groups=False).reset_index()
    overall = items.groupby(keys).apply(agg, include_groups=False).reset_index().assign(condition="ALL")
    out = pd.concat([by_cond, overall], ignore_index=True)
    order = {c: i for i, c in enumerate(C.CONDITIONS + ["ALL"])}
    return out.sort_values(keys + ["condition"], key=lambda s: s.map(order) if s.name == "condition" else s)


def main():
    items = build_items()
    C.TABLES.mkdir(parents=True, exist_ok=True)
    items.to_csv(C.TABLES / "item_scores.csv", index=False)
    summary = summarise(items)
    summary.to_csv(C.TABLES / "summary.csv", index=False, float_format="%.4f")

    print(f"{len(items)} scored answers -> {(C.TABLES / 'item_scores.csv').relative_to(C.ROOT)}")
    overall = summary[summary["condition"] == "ALL"]
    cols = ["system", "model", "lang", "n", "cer_mean", "number_recall", "claim_correct",
            "abstain_rate", "confidently_wrong_rate"]
    print(overall[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
