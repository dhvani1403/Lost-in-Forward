"""
Build docs/writeup.html from src/templates/writeup.html and the result tables.

    python src/build_writeup.py     (after final_results.py and make_figures.py)

The template holds {{Name}} placeholders for single numbers (from
results_final/numbers.json) and {{table:name}} for tables built from the CSVs.
A placeholder without a value stops the build, so the page can never show a
number that was not computed.
"""
import html
import json
import re

import pandas as pd

import config as C

FINAL = C.ROOT / "results_final"
TEMPLATE = C.ROOT / "src" / "templates" / "writeup.html"
OUT = C.ROOT / "docs" / "writeup.html"
ORDER = ["Tesseract", "Gemma 3 27B", "Qwen3-VL 30B", "Gemini 3.5 Flash-Lite", "Claude Haiku 5.5"]
SHORT = {"Gemini 3.5 Flash-Lite": "Gemini", "Claude Haiku 5.5": "Haiku", "Gemma 3 27B": "Gemma",
         "Qwen3-VL 30B": "Qwen", "Tesseract": "Tesseract"}


def pc(x):
    return "–" if pd.isna(x) else f"{100 * x:.0f}%"


def ci(lo, hi):
    return f' <span class="ci">{100 * lo:.0f}–{100 * hi:.0f}</span>'


def table(head, rows):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="tbl"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def reading_table():
    """Mean CER in English and Hindi at 14, 18 and 22 forwards, and the paired gap at 18."""
    cur = pd.read_csv(FINAL / "curves.csv")
    cur = cur[cur["metric"] == "cer"]
    gaps = pd.read_csv(FINAL / "gaps.csv")
    rows = []
    for m in ORDER:
        r = [html.escape(m)]
        for f in (14, 18, 22):
            for lang in ("en", "hi"):
                g = cur[(cur["model"] == m) & (cur["lang"] == lang) & (cur["forwards"] == f)].iloc[0]
                r.append(pc(g["mean"]))
        g = gaps[(gaps["model"] == m) & (gaps["forwards"] == 18) & (gaps["metric"] == "cer")].iloc[0]
        r.append(f"<b>+{100 * g.hi_minus_en:.0f}</b>" + ci(g.lo, g.hi))
        rows.append(r)
    head = ["System", "EN @14", "HI @14", "EN @18", "HI @18", "EN @22", "HI @22", "HI − EN @18 (pts)"]
    return table(head, rows)


def conf_table():
    conf = pd.read_csv(FINAL / "confidence.csv").set_index(["model", "lang"])
    rows = []
    for m in ORDER[1:]:
        hi, en = conf.loc[(m, "hi")], conf.loc[(m, "en")]
        warn = lambda v: f'<span class="warn">{pc(v)}</span>' if v >= 0.25 else pc(v)
        rows.append([html.escape(m), f"{hi.conf_misread:.0f}", f"{hi.conf_good:.0f}", f"{hi.auroc:.2f}",
                     warn(en.cw22), warn(hi.cw18), warn(hi.cw22)])
    return table(["Model", "Confidence when misread (HI)", "… when read well (HI)", "AUROC (HI)",
                  "Confidently wrong, EN @22", "HI @18", "HI @22"], rows)


CHECKS = [("baseline", "Main estimate"), ("strict_cer", "No spelling normalisation"),
          ("health", "Health claims"), ("money", "Money claims"), ("short", "Shorter half"), ("long", "Longer half"),
          ("only_notice", "Notice only"), ("only_news_card", "News card only"), ("only_good_morning", "Good morning only"),
          ("only_photo_post", "Photo post only"), ("only_social_post", "Social post only"), ("only_chat", "Chat only")]


def checks_table():
    k = pd.read_csv(FINAL / "checks.csv")
    models = [m for m in ORDER[1:] if m in set(k["model"])]
    rows = []
    for check, name in CHECKS:
        r = [name]
        for m in models:
            g = k[(k["model"] == m) & (k["check"] == check)].iloc[0]
            cell = f"+{100 * g.hi_minus_en:.0f}"
            r.append(cell + ("" if g.lo > 0 else "†"))
        rows.append(r)
    return table(["Variant"] + [SHORT[m] for m in models], rows)


def main():
    n = json.loads((FINAL / "numbers.json").read_text())
    tables = {"reading": reading_table(), "conf": conf_table(), "checks": checks_table()}
    text = TEMPLATE.read_text()

    def fill(mo):
        key = mo.group(1)
        if key.startswith("table:"):
            return tables[key[6:]]
        if key not in n:
            raise KeyError(f"no value for {{{{{key}}}}} in the write-up template")
        return html.escape(str(n[key]))

    out = re.sub(r"\{\{([\w:]+)\}\}", fill, text)
    OUT.write_text(out)
    print(f"wrote {OUT.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
