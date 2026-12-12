"""
Figures for the write-up (docs/figures/*.png), from results_final/ and the images.

    python src/make_figures.py        (after final_results.py)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import config as C

FINAL = C.ROOT / "results_final"
OUT = C.ROOT / "docs" / "figures"
LANG = ["en", "hi"]
COLOUR = {"en": "#2a6fdb", "hi": "#e0561b"}   # same as docs/style.css
NAME = {"en": "English", "hi": "Hindi"}
MODELS = ["Gemma 3 27B", "Qwen3-VL 30B", "Gemini 3.5 Flash-Lite", "Claude Haiku 5.5", "Tesseract"]
STEPS = [0, 14, 18, 22]
TEMPLATES = ["notice", "news_card", "good_morning", "photo_post", "social_post", "chat"]
TEMPLATE_NAMES = {"notice": "Notice", "news_card": "News card", "good_morning": "Good morning",
                  "photo_post": "Photo post", "social_post": "Social post", "chat": "Chat screenshot"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.color": "#444444", "ytick.color": "#444444", "legend.frameon": False,
    "figure.facecolor": "#fbfaf7", "axes.facecolor": "#fbfaf7", "savefig.facecolor": "#fbfaf7",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print("wrote", name)


def manifest():
    return pd.read_csv(C.DATA / "manifest_real.csv")


def templates_figure():
    """The six templates with a Hindi claim, before any forwarding."""
    m = manifest()
    fig, axes = plt.subplots(1, 6, figsize=(7.0, 2.4))
    for ax, t in zip(axes, ["photo_post", "news_card", "chat", "good_morning", "notice", "social_post"]):
        r = m[(m["template"] == t) & (m["lang"] == "hi") & (m["condition"] == "clean")].iloc[0]
        ax.imshow(Image.open(C.ROOT / r["path"]).convert("RGB"))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#cccccc")
        ax.set_title(TEMPLATE_NAMES[t], fontsize=7)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "templates")


def forwards_figure(claim="H02", template="news_card"):
    """One image in English and Hindi after 0, 14, 18 and 22 forwards, shown at the same size."""
    m = manifest()
    m = m[(m["claim_id"] == claim) & (m["template"] == template)]
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.6))
    for i, lang in enumerate(LANG):
        for j, f in enumerate(STEPS):
            r = m[(m["lang"] == lang) & (m["n_forwards"] == f)].iloc[0]
            ax = axes[i, j]
            ax.imshow(Image.open(C.ROOT / r["path"]).convert("RGB"), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#cccccc")
            ax.set_title(f"{'original' if f == 0 else f'{f} forwards'} · {r['width']} px wide", fontsize=6.5)
        axes[i, 0].set_ylabel(NAME[lang], fontsize=8)
    fig.subplots_adjust(wspace=0.06, hspace=0.14)
    save(fig, "forwards")


def curves_figure():
    """Reading error against forwards, English vs Hindi, one panel per system."""
    cur = pd.read_csv(FINAL / "curves.csv")
    cur = cur[cur["metric"] == "cer"]
    fig, axes = plt.subplots(1, len(MODELS), figsize=(7.0, 1.9), sharey=True)
    for ax, model in zip(axes, MODELS):
        d = cur[cur["model"] == model]
        for lang in LANG:
            g = d[d["lang"] == lang].sort_values("forwards")
            ax.fill_between(g["forwards"], g["lo"], g["hi"], color=COLOUR[lang], alpha=0.15, lw=0)
            ax.plot(g["forwards"], g["mean"], color=COLOUR[lang], lw=1.5, marker="o", ms=2.6, label=NAME[lang])
        ax.set_title(model if model != "Gemini 3.5 Flash-Lite" else "Gemini 3.5 F-Lite", loc="left", fontsize=7.5)
        ax.set_xticks(STEPS)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(-1, 23)
        ax.grid(axis="y", color="#eeeeee", lw=0.5)
        ax.set_xlabel("times forwarded")
    axes[0].set_ylabel("character error rate")
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1))
    save(fig, "curves")


def heat_figure():
    """Reading error by template and forward count (mean of the vision models)."""
    st = pd.read_csv(FINAL / "templates.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0))
    for ax, lang in zip(axes, LANG):
        grid = np.full((len(TEMPLATES), len(STEPS)), np.nan)
        for i, t in enumerate(TEMPLATES):
            for j, f in enumerate(STEPS):
                r = st[(st["template"] == t) & (st["lang"] == lang) & (st["forwards"] == f)]
                if len(r):
                    grid[i, j] = r["cer"].iloc[0]
        ax.imshow(grid, cmap="Oranges", vmin=0, vmax=1, aspect="auto")
        for i in range(len(TEMPLATES)):
            for j in range(len(STEPS)):
                v = grid[i, j]
                ax.text(j, i, f"{100 * v:.0f}%", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.55 else "#222222")
        ax.set_xticks(range(len(STEPS)), [str(s) for s in STEPS])
        ax.set_yticks(range(len(TEMPLATES)), [TEMPLATE_NAMES[t] for t in TEMPLATES] if lang == "en" else [])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{NAME[lang]}: character error rate", loc="left")
        ax.set_xlabel("times forwarded")
    save(fig, "heat")


def confident_figure():
    """Confidently wrong against forwards, per vision model."""
    cur = pd.read_csv(FINAL / "curves.csv")
    cur = cur[cur["metric"] == "confidently_wrong"]
    models = [m for m in MODELS if m != "Tesseract"]
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 1.75), sharey=True)
    for ax, model in zip(axes, models):
        d = cur[cur["model"] == model]
        for lang in LANG:
            g = d[d["lang"] == lang].sort_values("forwards")
            ax.plot(g["forwards"], g["mean"], color=COLOUR[lang], lw=1.5, marker="o", ms=2.6, label=NAME[lang])
        ax.set_title(model, loc="left", fontsize=7.5)
        ax.set_xticks(STEPS)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("times forwarded")
        ax.grid(axis="y", color="#eeeeee", lw=0.5)
    axes[0].set_ylabel("confidently wrong")
    axes[0].set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    save(fig, "confident")


def lettersize_figure():
    """Share of images read well against letter size, with the fitted curves (extra_analysis.py)."""
    import json
    cells = pd.read_csv(FINAL / "letter_size_cells.csv")
    cells = cells[cells["n_forwards"] > 0]
    fits = json.loads((FINAL / "letter_size_fits.json").read_text())
    models = [m for m in MODELS if m != "Tesseract"]
    xs = np.linspace(np.log2(3.5), np.log2(20), 200)
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 1.9), sharey=True)
    for ax, model in zip(axes, models):
        for lang in LANG:
            a, b = fits[f"{model}|{lang}"]
            ax.plot(2 ** xs, 1 / (1 + np.exp(-(a + b * xs))), color=COLOUR[lang], lw=1.3)
            c = cells[(cells["model"] == model) & (cells["lang"] == lang)]
            ax.scatter(c["px"], c["read_well"], s=10, color=COLOUR[lang], zorder=3, label=NAME[lang])
        ax.set_xscale("log")
        ax.set_xticks([4, 8, 16], ["4", "8", "16"])
        ax.minorticks_off()
        ax.set_xlim(3.4, 21)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", color="#eeeeee", lw=0.5)
        ax.set_title(model, loc="left", fontsize=7.5)
        ax.set_xlabel("letter size (px)")
    axes[0].set_ylabel("images read well")
    axes[0].set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    save(fig, "lettersize")


if __name__ == "__main__":
    templates_figure()
    forwards_figure()
    curves_figure()
    heat_figure()
    confident_figure()
    if (FINAL / "letter_size_fits.json").exists():
        lettersize_figure()
