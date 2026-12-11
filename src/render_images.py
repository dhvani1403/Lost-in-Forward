"""
Step 1: build the image dataset.

For every claim (40) and language (en, hi) this draws one forward-style
1080x1080 card, then makes 12 versions of it (conditions):

    clean     the original card (PNG)
    fwd1 ... fwd26 "forwarded" N times (N = 1, 5, 10, 16, 18, 20, 22, 24, 26):
              each forward shrinks the image by 10% and re-saves it as
              JPEG quality 60, like a chat app does
    lowres    shrunk to 25% and enlarged back (PNG)
    clutter   the same text on a busy, noisy background (PNG)

40 claims x 2 languages x 12 conditions = 960 images.

Design choices that keep the comparison fair:
  * The English and Hindi card of the same claim use the SAME colours, the SAME
    font size and the SAME clutter background. Language is the only thing
    that changes between them.
  * Everything random is seeded, so re-running gives identical images.

Run:  python src/render_images.py
"""
import csv
import io
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

import config as C

# ---------------------------------------------------------------------------
# 0. Hindi needs libraqm. Without it Pillow draws Devanagari letters one by one
#    (broken vowel signs, no conjuncts) and the whole Hindi half is invalid.
# ---------------------------------------------------------------------------
if not features.check("raqm"):
    sys.exit(
        "Pillow cannot shape Hindi text (libraqm missing).\n"
        "On macOS run:  brew install fribidi   then reinstall Pillow.\n"
        "Check with:    python -c \"from PIL import features; print(features.check('raqm'))\""
    )

W = H = C.IMAGE_SIZE
MARGIN_X, MARGIN_Y = 100, 130          # empty border around the text
FONT_SIZES = [64, 60, 56, 52, 48, 44, 40, 36]   # tried from largest to smallest
LINE_SPACING = 1.65                    # Devanagari needs room above/below the line
TIGHT_SPACING = 1.35                   # only for long Latin-script text (script set)

# (background, text colour) pairs typical of forwarded "notice" images.
PALETTES = [
    ("#0b5d4b", "#ffffff"),  # dark green
    ("#8b1e1e", "#ffffff"),  # maroon
    ("#12355b", "#ffffff"),  # navy
    ("#f4d35e", "#1b1b1b"),  # yellow
    ("#ffffff", "#1b1b1b"),  # white
    ("#4a1d6b", "#ffffff"),  # purple
]


# ---------------------------------------------------------------------------
# 1. Text layout
# ---------------------------------------------------------------------------
def is_devanagari(ch: str) -> bool:
    """True for Devanagari letters, signs, danda (।) and joiners."""
    return "ऀ" <= ch <= "ॿ" or "꣠" <= ch <= "ꣿ" or ch in "‌‍"


def is_gujarati(ch: str) -> bool:
    return "\u0a80" <= ch <= "\u0aff"


def script_of(ch: str) -> str:
    return "deva" if is_devanagari(ch) else "gujr" if is_gujarati(ch) else "latn"


def split_runs(word: str):
    """
    Split a word into runs of the same script, e.g. '₹500' stays one run,
    while a Hindi word stays one run. The Devanagari font has no Latin letters,
    so 'KYC' inside a Hindi sentence must be drawn with the Latin font.
    Gujarati works the same way with its own font.
    Returns a list of (text, script) with script in latn / deva / gujr.
    """
    runs = []
    for ch in word:
        sc = script_of(ch)
        if runs and runs[-1][1] == sc:
            runs[-1][0] += ch
        else:
            runs.append([ch, sc])
    return [(t, sc) for t, sc in runs]


def load_fonts(size: int):
    f = lambda path: ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.RAQM)
    fonts = {"latn": f(C.FONT_LATIN), "deva": f(C.FONT_DEVANAGARI)}
    if C.FONT_GUJARATI.exists():
        fonts["gujr"] = f(C.FONT_GUJARATI)
    return fonts


def word_width(word: str, fonts) -> float:
    return sum(fonts[dev].getlength(t) for t, dev in split_runs(word))


def wrap(text: str, fonts, max_width: int):
    """Greedy word wrap: keep adding words to a line until it would be too wide."""
    space = fonts["latn"].getlength(" ")
    lines, current, current_w = [], [], 0.0
    for word in text.split():
        w = word_width(word, fonts)
        extra = w if not current else space + w
        if current and current_w + extra > max_width:
            lines.append(current)
            current, current_w = [word], w
        else:
            current.append(word)
            current_w += extra
    if current:
        lines.append(current)
    return lines


def fits(text: str, size: int) -> bool:
    fonts = load_fonts(size)
    lines = wrap(text, fonts, W - 2 * MARGIN_X)
    return len(lines) * size * LINE_SPACING <= H - 2 * MARGIN_Y


def pick_font_size(texts) -> int:
    """Largest size at which ALL given texts (the en and hi version) fit."""
    for size in FONT_SIZES:
        if all(fits(t, size) for t in texts):
            return size
    raise ValueError(f"Text too long even at {FONT_SIZES[-1]}px: {texts[0][:60]}...")


def draw_text(img: Image.Image, text: str, size: int, fill: str, stroke: int = 0, stroke_fill: str = "#000000"):
    """Draw wrapped, centred text, switching font between Latin and Devanagari runs."""
    draw = ImageDraw.Draw(img)
    fonts = load_fonts(size)
    space = fonts["latn"].getlength(" ")
    lines = wrap(text, fonts, W - 2 * MARGIN_X)
    line_h = size * LINE_SPACING
    top = (H - len(lines) * line_h) / 2
    for i, line in enumerate(lines):
        line_w = sum(word_width(w, fonts) for w in line) + space * (len(line) - 1)
        x = (W - line_w) / 2
        baseline = top + i * line_h + size * 1.15
        for j, word in enumerate(line):
            for t, dev in split_runs(word):
                # anchor "ls" = left edge, baseline: keeps both fonts on one baseline
                draw.text((x, baseline), t, font=fonts[dev], fill=fill, anchor="ls",
                          stroke_width=stroke, stroke_fill=stroke_fill)
                x += fonts[dev].getlength(t)
            if j < len(line) - 1:
                x += space


# ---------------------------------------------------------------------------
# 2. The seven conditions
# ---------------------------------------------------------------------------
def make_clean(text: str, size: int, rng: random.Random) -> Image.Image:
    bg, fg = rng.choice(PALETTES)
    img = Image.new("RGB", (W, H), bg)
    # thin inner border, a common decoration on "notice" forwards
    ImageDraw.Draw(img).rounded_rectangle([40, 40, W - 40, H - 40], radius=30, outline=fg, width=4)
    draw_text(img, text, size, fill=fg)
    return img


def make_clutter_background(rng: random.Random) -> Image.Image:
    """Random shapes, lines and pixel noise: a 'busy' photo-like background."""
    img = Image.new("RGB", (W, H), tuple(rng.randint(60, 200) for _ in range(3)))
    d = ImageDraw.Draw(img)
    for _ in range(70):
        x0, y0 = rng.randint(-200, W), rng.randint(-200, H)
        r = rng.randint(40, 260)
        colour = tuple(rng.randint(0, 255) for _ in range(3))
        if rng.random() < 0.5:
            d.ellipse([x0, y0, x0 + r, y0 + r], fill=colour)
        else:
            d.rectangle([x0, y0, x0 + r, y0 + rng.randint(20, 200)], fill=colour)
    for _ in range(40):
        d.line([rng.randint(0, W), rng.randint(0, H), rng.randint(0, W), rng.randint(0, H)],
               fill=tuple(rng.randint(0, 255) for _ in range(3)), width=rng.randint(2, 10))
    noise = np.random.default_rng(rng.randint(0, 2**32 - 1)).normal(0, 28, (H, W, 3))
    arr = np.clip(np.asarray(img, dtype=np.float32) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def make_clutter(text: str, size: int, background: Image.Image) -> Image.Image:
    img = background.copy()
    # white text with a dark outline, as people do when writing over photos
    draw_text(img, text, size, fill="#ffffff", stroke=max(2, size // 14), stroke_fill="#000000")
    return img


def forward_once(img: Image.Image) -> Image.Image:
    """One forward: shrink 10%, then JPEG-compress at quality 60."""
    new_size = max(1, round(img.width * C.FORWARD_SHRINK))
    small = img.resize((new_size, new_size), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=C.FORWARD_JPEG_QUALITY)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def make_lowres(img: Image.Image) -> Image.Image:
    small_size = round(W * C.LOWRES_FACTOR)
    small = img.resize((small_size, small_size), Image.Resampling.BICUBIC)
    return small.resize((W, H), Image.Resampling.BICUBIC)


# ---------------------------------------------------------------------------
# 3. Main loop
# ---------------------------------------------------------------------------
def save_jpeg_exactly(img: Image.Image, path):
    """Save the last forward with the same quality, so the file IS the forwarded file."""
    img.save(path, format="JPEG", quality=C.FORWARD_JPEG_QUALITY)


def plain_sizes():
    """Font size per claim used for the en/hi plain cards (from data/manifest.csv)."""
    with open(C.DATA / "manifest.csv", encoding="utf-8") as f:
        return {r["claim_id"]: int(r["font_size"]) for r in csv.DictReader(f)}


def main():
    global LINE_SPACING
    if C.SET == "real":
        raise SystemExit("render_images.py draws the plain text cards: run it with LITF_SET=plain or "
                         "LITF_SET=script. The realistic set is drawn by render_realistic.py.")
    C.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.CLAIMS_CSV, encoding="utf-8") as f:
        claims = list(csv.DictReader(f))

    rows = []
    for claim in claims:
        cid = claim["id"]
        texts = {lang: claim[C.LANG_COLUMN[lang]].strip() for lang in C.LANGS}
        size = pick_font_size(list(texts.values()))
        spacing = {lang: LINE_SPACING for lang in texts}
        if C.SET == "script":
            # Same font size as the en/hi cards of this claim: glyph size is what
            # forwarding destroys, so it must not change between languages.
            # Hindi in Latin letters runs longer than English; where it does not
            # fit, its lines are set closer (1.35 instead of 1.65, which Latin
            # script needs less of) and may use more of the card's height.
            size = plain_sizes()[cid]
            for lang, t in texts.items():
                if not fits(t, size):
                    n = len(wrap(t, load_fonts(size), W - 2 * MARGIN_X))
                    assert lang == "hi-Latn" and n * size * TIGHT_SPACING <= H - 2 * 80, (cid, lang)
                    spacing[lang] = TIGHT_SPACING
                    print(f"{cid} {lang}: {n} lines, line spacing {TIGHT_SPACING}")

        # Seed per claim, so the en and hi cards get identical colours and clutter.
        style_seed = f"{C.SEED}-{cid}"
        clutter_bg = make_clutter_background(random.Random(style_seed + "-clutter"))

        for lang, text in texts.items():
            LINE_SPACING, default = spacing[lang], LINE_SPACING
            clean = make_clean(text, size, random.Random(style_seed + "-palette"))
            versions = {"clean": (clean, 0), "lowres": (make_lowres(clean), None),
                        "clutter": (make_clutter(text, size, clutter_bg), None)}

            img = clean
            for step in range(1, max(C.FORWARD_STEPS) + 1):
                img = forward_once(img)
                if step in C.FORWARD_STEPS:
                    versions[f"fwd{step}"] = (img, step)

            for condition in C.CONDITIONS:
                out, n_fwd = versions[condition]
                image_id = f"{cid}_{lang}_{condition}"
                ext = "jpg" if condition.startswith("fwd") else "png"
                path = C.IMAGES_DIR / f"{image_id}.{ext}"
                if ext == "jpg":
                    save_jpeg_exactly(out, path)
                else:
                    out.save(path, format="PNG")
                rows.append({
                    "image_id": image_id, "claim_id": cid, "topic": claim["topic"],
                    "lang": lang, "condition": condition,
                    "n_forwards": "" if n_fwd is None else n_fwd,
                    "path": str(path.relative_to(C.ROOT)),
                    "width": out.width, "height": out.height,
                    "font_size": size, "line_spacing": LINE_SPACING, "n_chars": len(text),
                })
            LINE_SPACING = default
        print(f"{cid}: font {size}px")

    with open(C.MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} images to {C.IMAGES_DIR.relative_to(C.ROOT)}/ "
          f"and {C.MANIFEST_CSV.relative_to(C.ROOT)}")
    make_contact_sheet(rows)


def make_contact_sheet(rows, claim_ids=("H13", "M02")):
    """One overview picture: two claims x two languages x all 7 conditions."""
    thumb = 220
    picked = [r for r in rows if r["claim_id"] in claim_ids]
    n_rows = len(claim_ids) * len(C.LANGS)
    sheet = Image.new("RGB", (thumb * len(C.CONDITIONS), thumb * n_rows), "white")
    for r in picked:
        col = C.CONDITIONS.index(r["condition"])
        row = claim_ids.index(r["claim_id"]) * len(C.LANGS) + C.LANGS.index(r["lang"])
        # Thumbnails are scaled to the same size so the degradation is visible.
        im = Image.open(C.ROOT / r["path"]).convert("RGB").resize((thumb, thumb), Image.Resampling.NEAREST)
        sheet.paste(im, (col * thumb, row * thumb))
    out = C.FIGURES / "contact_sheet.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"Contact sheet: {out.relative_to(C.ROOT)}  (columns: {', '.join(C.CONDITIONS)})")


if __name__ == "__main__":
    main()
