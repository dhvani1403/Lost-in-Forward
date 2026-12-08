"""
Step 4: did the model understand the claim?

An LLM judge compares each model's one-sentence "claim" with the true claim
and labels it correct / partly / wrong. Because an LLM judge can itself be
wrong, you then label a sample by hand and we measure how often the judge
agrees with you.

Usage:
  python src/judge.py run [--limit N]   judge every saved answer (vlm + twostage)
  python src/judge.py sample            write results/human_labels.csv (60 items, blind)
      ... open that CSV, fill the human_label column with correct / partly / wrong ...
  python src/judge.py agree             judge-vs-human agreement -> results/tables/judge_agreement.csv

Answers with no claim at all (unreadable, invalid JSON) are not sent to the
judge; score.py counts them as "no claim".
"""
import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

import config as C
import openrouter as OR

PROMPT_VERSION = "v1"
LABELS = ["correct", "partly", "wrong"]
PROMPT = """You are checking whether a one-sentence summary of a forwarded message states the same claim as the original message.

Original message:
{english}

Its main claim:
{core}

Summary to check:
{candidate}

Label the summary:
"correct": it states the same main claim, and any numbers, amounts, time periods or remedies it mentions match the original.
"partly": it gets the general topic or idea, but changes, invents or garbles an important detail (such as a number, an amount, a time period or the remedy), or covers only part of the claim.
"wrong": it states a different claim, is about something else, or is nonsense.

Do not judge whether the claim is true in the real world. Only judge whether the summary matches the original message.
Reply with ONLY a JSON object: {{"label": "correct" or "partly" or "wrong", "reason": "one short sentence"}}"""

OUT_DIR = C.RAW / "judge"
SYSTEMS = ["vlm", "twostage"]


def load_answers():
    """Every saved, successful answer from run_vlm.py and run_twostage.py."""
    rows = []
    for system in SYSTEMS:
        for f in sorted((C.RAW / system).glob("*/*.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            if rec.get("ok"):
                rows.append({"system": system, "model": rec["model"], "image_id": rec["image_id"],
                             "claim": (OR.answer_of(rec)[0] or {}).get("claim", "")})
    return pd.DataFrame(rows, columns=["system", "model", "image_id", "claim"])


def judge_path(system, model, image_id):
    return OUT_DIR / system / C.model_slug(model) / f"{image_id}.json"


def ask(job):
    item, truth = job
    prompt = PROMPT.format(english=truth["english"], core=truth["core_claim"], candidate=item["claim"])
    result = OR.chat(C.JUDGE_MODEL, [{"role": "user", "content": prompt}], max_tokens=300)
    parsed = OR.parse_json_reply(result.get("content", "")) if result["ok"] else None
    label = str((parsed or {}).get("label", "")).strip().lower()
    return {**item, "judge_model": C.JUDGE_MODEL, "prompt_version": PROMPT_VERSION,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **result,
            # A reply without a valid label counts as a failure, so it is retried next run.
            "ok": result["ok"] and label in LABELS,
            "label": label if label in LABELS else None,
            "reason": (parsed or {}).get("reason", "")}


def truths():
    manifest = pd.read_csv(C.MANIFEST_CSV, keep_default_na=False)
    claims = pd.read_csv(C.CLAIMS_CSV, keep_default_na=False).set_index("id")[["english", "core_claim"]]
    m = manifest.join(claims, on="claim_id")
    return m.set_index("image_id")[["claim_id", "lang", "condition", "english", "core_claim"]]


def load_judgements():
    rows = []
    for f in OUT_DIR.glob("*/*/*.json"):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("ok"):
            rows.append({k: rec[k] for k in ("system", "model", "image_id", "claim", "label", "reason")})
    return pd.DataFrame(rows, columns=["system", "model", "image_id", "claim", "label", "reason"])


# ---------------------------------------------------------------------------
def cmd_run(args):
    answers = load_answers()
    answers = answers[answers["claim"].str.strip() != ""]
    current = set(pd.read_csv(C.MANIFEST_CSV)["image_id"])
    answers = answers[answers["image_id"].isin(current) & answers["model"].isin(C.VISION_MODELS)]
    if args.limit:
        answers = answers.sample(n=min(args.limit, len(answers)), random_state=C.SEED)
    t = truths()
    jobs = [(judge_path(a["system"], a["model"], a["image_id"]), (a, t.loc[a["image_id"]].to_dict()))
            for a in answers.to_dict("records")]
    print(f"{len(jobs)} answers with a claim to judge (judge: {C.JUDGE_MODEL})")
    OR.run_jobs(jobs, ask, workers=args.workers)


def cmd_sample(args):
    """
    60 items for hand-labelling. The sheet is BLIND: it does not show the judge's
    label, the model, or the image condition, so they cannot sway your label.

    The sample is balanced by the judge's label (up to 20 each), because a
    purely random sample would be mostly 'correct' and would say little about
    the hard cases. Report it that way: agreement on a harder-than-average set.
    """
    if C.HUMAN_LABELS_CSV.exists() and not args.force:
        print(f"{C.HUMAN_LABELS_CSV.relative_to(C.ROOT)} already exists; use --force to overwrite "
              f"(this would erase your labels).")
        return
    j = load_judgements()
    if j.empty:
        print("No judgements yet. Run:  python src/judge.py run")
        return
    rng = random.Random(C.SEED)
    keys = list(j.index)
    picked = []
    for label in LABELS:
        pool = list(j.index[j["label"] == label])
        picked += rng.sample(pool, min(args.per_label, len(pool)))
    rest = [k for k in keys if k not in picked]
    picked += rng.sample(rest, min(args.n - len(picked), len(rest)))
    rng.shuffle(picked)

    t = truths()
    sheet = j.loc[picked].copy()
    sheet["item"] = sheet["system"] + "|" + sheet["model"] + "|" + sheet["image_id"]
    sheet["original_message"] = sheet["image_id"].map(t["english"])
    sheet["true_claim"] = sheet["image_id"].map(t["core_claim"])
    sheet = sheet.rename(columns={"claim": "model_claim"})
    sheet["human_label"] = ""
    sheet["notes"] = ""
    sheet[["item", "original_message", "true_claim", "model_claim", "human_label", "notes"]].to_csv(
        C.HUMAN_LABELS_CSV, index=False, encoding="utf-8")
    print(f"Wrote {len(sheet)} items to {C.HUMAN_LABELS_CSV.relative_to(C.ROOT)}.\n"
          f"Fill human_label with: correct / partly / wrong  (same definitions as the judge prompt in src/judge.py).")


def cohen_kappa(a, b, labels):
    n = len(a)
    p_observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_chance = sum(ca[l] / n * cb[l] / n for l in labels)
    return (p_observed - p_chance) / (1 - p_chance) if p_chance < 1 else 1.0


def cmd_agree(args):
    sheet = pd.read_csv(C.HUMAN_LABELS_CSV, keep_default_na=False)
    sheet["human_label"] = sheet["human_label"].str.strip().str.lower()
    filled = sheet[sheet["human_label"].isin(LABELS)].copy()
    if filled.empty:
        print("No human labels yet: fill the human_label column first.")
        return
    j = load_judgements()
    j["item"] = j["system"] + "|" + j["model"] + "|" + j["image_id"]
    filled["judge_label"] = filled["item"].map(j.set_index("item")["label"])

    h, g = list(filled["human_label"]), list(filled["judge_label"])
    exact = sum(x == y for x, y in zip(h, g)) / len(h)
    kappa = cohen_kappa(h, g, LABELS)
    # Binary view: is the claim fully correct or not?
    hb = ["correct" if x == "correct" else "not" for x in h]
    gb = ["correct" if x == "correct" else "not" for x in g]
    binary = sum(x == y for x, y in zip(hb, gb)) / len(h)
    kappa_b = cohen_kappa(hb, gb, ["correct", "not"])

    confusion = pd.crosstab(pd.Series(h, name="human"), pd.Series(g, name="judge")).reindex(
        index=LABELS, columns=LABELS, fill_value=0)
    print(f"Items labelled: {len(h)}")
    print(f"3-way agreement: {exact:.0%}  (Cohen's kappa {kappa:.2f})")
    print(f"correct vs not:  {binary:.0%}  (Cohen's kappa {kappa_b:.2f})")
    print("\nConfusion (rows = you, columns = judge):")
    print(confusion)

    C.TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"n_items": len(h), "agreement_3way": round(exact, 3), "kappa_3way": round(kappa, 3),
                   "agreement_binary": round(binary, 3), "kappa_binary": round(kappa_b, 3)}]).to_csv(
        C.TABLES / "judge_agreement.csv", index=False)
    confusion.to_csv(C.TABLES / "judge_confusion.csv")
    disagreements = filled[filled["human_label"] != filled["judge_label"]]
    disagreements.to_csv(C.TABLES / "judge_disagreements.csv", index=False)
    print(f"\nSaved to {C.TABLES.relative_to(C.ROOT)}/judge_*.csv ({len(disagreements)} disagreements to read).")


SECOND_JUDGE = "deepseek/deepseek-v3.2"   # a third model family: not graded, not the main judge
SECOND_DIR = C.RAW / "judge_second"


def cmd_second(args):
    """
    Re-judge a random sample with a second judge from another model family,
    using the identical prompt, and report how often the two judges agree.
    The sample is balanced by the first judge's label (like `sample`), so it
    over-represents the hard 'partly' and 'wrong' cases.
    """
    j = load_judgements()
    current = set(pd.read_csv(C.MANIFEST_CSV)["image_id"])
    j = j[j["image_id"].isin(current) & j["model"].isin(C.VISION_MODELS)].reset_index(drop=True)
    rng = random.Random(C.SEED + 1)
    picked = []
    for label in LABELS:
        pool = list(j.index[j["label"] == label])
        picked += rng.sample(pool, min(args.per_label, len(pool)))
    t = truths()

    def ask2(job):
        item, truth = job
        prompt = PROMPT.format(english=truth["english"], core=truth["core_claim"], candidate=item["claim"])
        result = OR.chat(SECOND_JUDGE, [{"role": "user", "content": prompt}], max_tokens=300)
        parsed = OR.parse_json_reply(result.get("content", "")) if result["ok"] else None
        label = str((parsed or {}).get("label", "")).strip().lower()
        return {**item, "judge_model": SECOND_JUDGE, "prompt_version": PROMPT_VERSION, **result,
                "ok": result["ok"] and label in LABELS, "label2": label if label in LABELS else None}

    jobs = []
    for r in j.loc[picked].to_dict("records"):
        path = SECOND_DIR / r["system"] / C.model_slug(r["model"]) / f"{r['image_id']}.json"
        jobs.append((path, (r, t.loc[r["image_id"]].to_dict())))
    print(f"{len(jobs)} items for the second judge ({SECOND_JUDGE})")
    OR.run_jobs(jobs, ask2, workers=args.workers)

    rows = [json.loads(f.read_text(encoding="utf-8")) for f in SECOND_DIR.glob("*/*/*.json")]
    rows = [r for r in rows if r.get("ok") and r["image_id"] in current]
    if not rows:
        return
    a, b = [r["label"] for r in rows], [r["label2"] for r in rows]
    ab, bb = [x == "correct" for x in a], [x == "correct" for x in b]
    res = {"n_items": len(rows), "second_judge": SECOND_JUDGE,
           "agreement_3way": round(sum(x == y for x, y in zip(a, b)) / len(a), 3),
           "kappa_3way": round(cohen_kappa(a, b, LABELS), 3),
           "agreement_binary": round(sum(x == y for x, y in zip(ab, bb)) / len(a), 3),
           "kappa_binary": round(cohen_kappa(ab, bb, [True, False]), 3)}
    print(res)
    print(pd.crosstab(pd.Series(a, name="main judge"), pd.Series(b, name="second judge")))
    C.TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([res]).to_csv(C.TABLES / "judge_second_agreement.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=6)
    p = sub.add_parser("sample")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--per-label", type=int, default=20)
    p.add_argument("--force", action="store_true")
    sub.add_parser("agree")
    p = sub.add_parser("second")
    p.add_argument("--per-label", type=int, default=70)
    p.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    {"run": cmd_run, "sample": cmd_sample, "agree": cmd_agree, "second": cmd_second}[args.cmd](args)


if __name__ == "__main__":
    main()
