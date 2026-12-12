"""
Realistic forwards: the same claims, drawn the way real forwards look.

Six templates, most built around a photo (data/backgrounds/, made by
make_backgrounds.py), with emoji, several fonts and colours. As in real
forwards, numbers (amounts, days, percentages) are marked with a highlighter
box, and reposted images carry a watermark handle:

  photo_post   portrait image: photo on top, warning sticker, coloured caption
               panel with a yellow headline, "share" footer          (1080x1350)
  news_card    photo background, red "BREAKING NEWS" banner, headline on
               black ticker strips, darkened lower half              (1080x1080)
  chat         phone screenshot of a busy family group: status bar, group
               header, ordinary messages from relatives, the "Forwarded
               many times" message with the photo, a reply           (1080x2340)
  good_morning flowered "Good Morning / सुप्रभात" greeting card with the
               photo and the claim                                   (1080x1350)
  notice       yellow "NOTICE / सूचना" poster with hazard stripes, text only (1080x1350)
  social_post  screenshot of a post on a generic social network: avatar,
               account name, text, photo, like counts                (1080x1350)

The pilot used the first three styles on 6 claims. The full set (--all) gives
each claim three of the six styles, rotated so every style covers 20 claims,
at 0, 14, 18 and 22 forwards: 40 x 2 languages x 3 styles x 4 = 960 images.

Control is kept the same way as in render_images.py: for a given claim and
template, the English and Hindi images use the same photo, colours, layout
and font size. Only the language changes. The fixed labels (banner, footer,
chat UI) are translated too, as a phone set to Hindi would show them.

The claim text is the ground truth. Labels like "BREAKING NEWS" are extra
text in the image; they are listed in the manifest (extra_text), and scoring
for this set ignores extra text before or after the claim (see score.py).

Usage:
  python src/render_realistic.py                 the pilot (claims and conditions below)
  python src/render_realistic.py --all           every claim (needs a background photo per claim)
"""
import argparse
import csv
import io
import random
import textwrap

from PIL import Image, ImageDraw, ImageFilter, ImageFont

import config as C
import render_images  # noqa: F401  (stops with a clear message if Hindi shaping is unavailable)

OUT_DIR = C.DATA / "images_real"
MANIFEST = C.DATA / "manifest_real.csv"
BACKGROUNDS = C.DATA / "backgrounds"

PILOT_CLAIMS = ["H01", "H05", "H13", "M01", "M02", "M17"]
PILOT_FORWARDS = [0, 18, 22]          # 0 = clean
PILOT_TEMPLATES = ["photo_post", "news_card", "chat"]

# Full set: six styles. Each claim gets three of them, rotated so that every
# style is used for 20 claims and neighbouring claims look different.
TEMPLATES = ["photo_post", "news_card", "chat", "good_morning", "notice", "social_post"]
FULL_FORWARDS = [0, 14, 18, 22]


def templates_for(claim_index):
    """Claim 0 -> styles 0, 2, 4; claim 1 -> 1, 3, 5; claim 2 -> 2, 4, 0; ..."""
    return [TEMPLATES[(claim_index + k) % len(TEMPLATES)] for k in (0, 2, 4)]

F_HEAD = str(C.FONTS_DIR / "Mukta-ExtraBold.ttf")
F_BOLD = str(C.FONTS_DIR / "Hind-Bold.ttf")
F_REG = str(C.FONTS_DIR / "Hind-Regular.ttf")
F_EMOJI = str(C.FONTS_DIR / "NotoColorEmoji.ttf")

LABELS = {
    "important": {"en": "IMPORTANT MESSAGE", "hi": "ज़रूरी सूचना"},
    "share": {"en": "Share in all groups", "hi": "सभी ग्रुप में भेजें"},
    "breaking": {"en": "BREAKING NEWS", "hi": "ब्रेकिंग न्यूज़"},
    "group": {"en": "Family Group", "hi": "परिवार ग्रुप"},
    "forwarded": {"en": "Forwarded many times", "hi": "कई बार फ़ॉरवर्ड किया गया"},
    "today": {"en": "Today", "hi": "आज"},
    "message": {"en": "Message", "hi": "मैसेज"},
    "morning": {"en": "Good Morning", "hi": "सुप्रभात"},
    "notice": {"en": "NOTICE", "hi": "सूचना"},
    "account_health": {"en": "Health Tips Daily", "hi": "हेल्थ टिप्स डेली"},
    "account_money": {"en": "Money Guru", "hi": "मनी गुरु"},
    "ago": {"en": "2h", "hi": "2 घंटे"},
    "live": {"en": "LIVE", "hi": "लाइव"},
    "ticker": {"en": "BREAKING NEWS • BIG NEWS • SHARE NOW", "hi": "ब्रेकिंग न्यूज़ • बड़ी ख़बर • अभी शेयर करें"},
    "watermark": {"en": "@daily_updates", "hi": "@daily_updates"},
    "sender": {"en": "Mama ji", "hi": "मामा जी"},
}

# Other messages in the chat thread, so the screenshot looks like a real busy
# family group. (sender, message) in each language; same layout in both.
CHAT_BEFORE = {
    "en": [("Ramesh Uncle", "Good morning everyone"), ("Priya", "Did everyone reach home safely?"),
           ("Sunita Aunty", "Yes beta, all good"), ("Rahul", "Happy birthday Neha didi!")],
    "hi": [("रमेश अंकल", "सभी को सुप्रभात"), ("प्रिया", "सब लोग घर ठीक से पहुँच गए?"),
           ("सुनीता आंटी", "हाँ बेटा, सब ठीक है"), ("राहुल", "नेहा दीदी को जन्मदिन की बधाई!")],
}
CHAT_AFTER = {"en": [("Sunita Aunty", "Very useful, thank you")], "hi": [("सुनीता आंटी", "बहुत काम की जानकारी, धन्यवाद")]}
SENDER_COLOURS = ["#c2185b", "#2e7d32", "#6a1b9a", "#ef6c00", "#00838f"]
PANEL_COLOURS = ["#5c0b0b", "#0b3d2e", "#1d2a5c", "#3d1f5c", "#4a2b00", "#0f3a4a"]


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def font(path, size):
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)


def wrap(text, f, max_w):
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and f.getlength(trial) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def split_headline(text):
    """First sentence becomes the headline, the rest the body (as forwards are written)."""
    for i, ch in enumerate(text):
        if ch in ".!?:।" and i > 10 and (i + 1 == len(text) or text[i + 1] == " "):
            return text[: i + 1], text[i + 1:].strip()
    return text, ""


def emoji(img, ch, xy, size):
    """Colour emoji only render at 109 px, so draw there and scale."""
    tile = Image.new("RGBA", (136, 128), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((0, 0), ch, font=font(F_EMOJI, 109), embedded_color=True)
    tile = tile.crop(tile.getbbox() or (0, 0, 1, 1)).resize((size, size), Image.Resampling.LANCZOS)
    img.paste(tile, (int(xy[0]), int(xy[1])), tile)


def cover(photo, w, h):
    """Resize and centre-crop a photo to fill w x h."""
    scale = max(w / photo.width, h / photo.height)
    p = photo.resize((round(photo.width * scale), round(photo.height * scale)), Image.Resampling.LANCZOS)
    left, top = (p.width - w) // 2, (p.height - h) // 2
    return p.crop((left, top, left + w, top + h))


def text_block_height(headline, body, size, max_w, gap=1.45):
    fh, fb = font(F_HEAD, size), font(F_BOLD, round(size * 0.82))
    n_h, n_b = len(wrap(headline, fh, max_w)), len(wrap(body, fb, max_w)) if body else 0
    return n_h * size * gap + n_b * size * 0.82 * gap + (size * 0.4 if body else 0)


def fit(claim_texts, max_w, max_h, sizes=range(64, 27, -2)):
    """Largest size at which the headline+body of EVERY language version fits."""
    for s in sizes:
        if all(text_block_height(*split_headline(t), s, max_w) <= max_h for t in claim_texts):
            return s
    return sizes[-1]


def has_number(word):
    return any(ch.isdigit() for ch in word) or "₹" in word


def draw_words(d, xy, line, f, fill, size, highlight=None, stroke=0):
    """
    Draw one line word by word. Real forwards mark the numbers (amounts, days,
    percentages) in another colour on a highlighter box; `highlight` is
    (text colour, box colour) for words that contain a digit or the ₹ sign.
    """
    x, y = xy
    space = f.getlength(" ")
    for word in line.split(" "):
        w = f.getlength(word)
        colour = fill
        if highlight and has_number(word):
            colour, box = highlight
            d.rounded_rectangle([x - 6, y - size * 0.98, x + w + 6, y + size * 0.3], radius=8, fill=box)
        d.text((x, y), word, font=f, fill=colour, anchor="ls", stroke_width=stroke, stroke_fill="#000000")
        x += w + space


def draw_claim(img, text, size, box, head_fill, body_fill, align="center", ticker=None, stroke=0, highlight=None):
    """Headline (big, coloured) then body, wrapped inside box=(x0, y0, x1, y1), vertically centred."""
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    headline, body = split_headline(text)
    fh, fb = font(F_HEAD, size), font(F_BOLD, round(size * 0.82))
    rows = [(l, fh, head_fill, size) for l in wrap(headline, fh, x1 - x0)]
    rows += [(l, fb, body_fill, round(size * 0.82)) for l in wrap(body, fb, x1 - x0)] if body else []
    total = sum(s * 1.45 for *_, s in rows) + (size * 0.4 if body else 0)
    y = y0 + (y1 - y0 - total) / 2
    for i, (line, f, fill, s) in enumerate(rows):
        w = f.getlength(line)
        x = x0 + ((x1 - x0) - w) / 2 if align == "center" else x0
        if ticker and f is fh:   # black strip behind each headline line, like a TV ticker
            d.rectangle([x - 14, y - 2, x + w + 14, y + s * 1.32], fill=ticker)
        draw_words(d, (x, y + s * 1.05), line, f, fill, s, highlight, stroke)
        y += s * 1.45
        if body and i + 1 < len(rows) and rows[i + 1][1] is fb and f is fh:
            y += size * 0.4


# ---------------------------------------------------------------------------
# Templates. Each returns (image, extra_text) for one language.
# `size` is shared between the en and hi version of the same claim + template.
# ---------------------------------------------------------------------------
def photo_post(text, lang, photo, size, rng):
    W, H, PH = 1080, 1350, 760
    img = Image.new("RGB", (W, H), rng.choice(PANEL_COLOURS))
    img.paste(cover(photo, W, PH), (0, 0))
    d = ImageDraw.Draw(img)
    # warning sticker over the photo
    label = LABELS["important"][lang]
    f = font(F_HEAD, 46)
    lw = f.getlength(label)
    d.rounded_rectangle([40, 40, 40 + lw + 170, 132], radius=22, fill="#d90429")
    emoji(img, "⚠️", (60, 56), 60)
    d.text((140, 112), label, font=f, fill="white", anchor="ls")
    emoji(img, "⚠️", (150 + lw, 56), 60)
    # channel watermark in the corner of the photo, as reposted images carry
    wm = LABELS["watermark"][lang]
    fw = font(F_BOLD, 34)
    wl = Image.new("RGBA", (int(fw.getlength(wm)) + 40, 60), (0, 0, 0, 0))
    ImageDraw.Draw(wl).text((20, 45), wm, font=fw, fill=(255, 255, 255, 170), anchor="ls",
                            stroke_width=2, stroke_fill=(0, 0, 0, 120))
    img.paste(wl, (W - wl.width - 20, PH - 80), wl)
    draw_claim(img, text, size, (50, PH + 20, W - 50, H - 95), "#ffd60a", "white", highlight=("#111111", "#ffd60a"))
    # footer
    share = LABELS["share"][lang]
    f = font(F_BOLD, 38)
    sw = f.getlength(share)
    d.text(((W - sw) / 2, H - 38), share, font=f, fill="#f1f1f1", anchor="ls")
    emoji(img, "🙏", ((W - sw) / 2 - 64, H - 82), 50)
    emoji(img, "🙏", ((W + sw) / 2 + 14, H - 82), 50)
    return img, [label, wm, share]


def news_card(text, lang, photo, size, rng):
    W = H = 1080
    img = cover(photo, W, H).convert("RGBA")
    # darken the lower part so the text is readable, as news-style forwards do
    shade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shade)
    for y in range(380, H):
        sd.line([(0, y), (W, y)], fill=(0, 0, 0, min(225, int((y - 380) * 0.55))))
    img = Image.alpha_composite(img, shade).convert("RGB")
    d = ImageDraw.Draw(img)
    label = LABELS["breaking"][lang]
    f = font(F_HEAD, 54)
    lw = f.getlength(label)
    d.rectangle([0, 50, lw + 150, 140], fill="#e10600")
    emoji(img, "🔴", (30, 68), 54)
    d.text((105, 120), label, font=f, fill="white", anchor="ls")
    live = LABELS["live"][lang]
    fl = font(F_HEAD, 40)
    lw2 = fl.getlength(live)
    d.rounded_rectangle([W - lw2 - 110, 60, W - 40, 130], radius=10, fill="#111111")
    d.ellipse([W - lw2 - 92, 82, W - lw2 - 66, 108], fill="#ff2d2d")
    d.text((W - lw2 - 55, 113), live, font=fl, fill="white", anchor="ls")
    draw_claim(img, text, size, (50, 470, W - 50, H - 110), "#ffe600", "white", ticker="#000000",
               highlight=("#ffffff", "#e10600"))
    # ticker bar along the bottom edge
    tick = LABELS["ticker"][lang]
    d.rectangle([0, H - 72, W, H], fill="#e10600")
    d.rectangle([0, H - 72, 190, H], fill="#ffe600")
    d.text((95, H - 22), label.split()[0], font=font(F_HEAD, 34), fill="#111111", anchor="ms")
    d.text((215, H - 22), tick, font=font(F_BOLD, 34), fill="white", anchor="ls")
    return img, [label, live, label.split()[0], tick]


def status_bar(d, W, colour="white", battery="78%"):
    """Phone status bar: time, signal bars, network, battery."""
    d.text((50, 62), "9:41", font=font(F_BOLD, 38), fill=colour, anchor="ls")
    for i in range(4):                                   # signal bars
        d.rectangle([760 + i * 16, 58 - (i + 1) * 8, 770 + i * 16, 58], fill=colour)
    d.text((838, 60), "4G", font=font(F_BOLD, 30), fill=colour, anchor="ls")
    d.text((925, 60), battery, font=font(F_BOLD, 28), fill=colour, anchor="rs")
    d.rounded_rectangle([935, 34, 1010, 62], radius=6, outline=colour, width=3)
    d.rectangle([941, 40, 990, 56], fill=colour)


def chat(text, lang, photo, size, rng):
    """A busy family-group thread; the forwarded message sits among ordinary chat."""
    W, H = 1080, 2340
    img = Image.new("RGB", (W, H), "#ece5dd")
    d = ImageDraw.Draw(img)
    for _ in range(260):                                  # faint wallpaper pattern
        x, y, r = rng.randint(0, W), rng.randint(260, H - 160), rng.randint(6, 18)
        d.ellipse([x, y, x + r, y + r], outline="#ddd3c7", width=3)
    # header (generic chat app, no brand)
    d.rectangle([0, 0, W, 250], fill="#2f4f6f")
    status_bar(d, W)
    d.line([(55, 170), (95, 135)], fill="white", width=7)
    d.line([(55, 170), (95, 205)], fill="white", width=7)
    d.ellipse([125, 115, 235, 225], fill="#b8c4d0")
    d.ellipse([158, 135, 202, 179], fill="#eef2f5")
    d.pieslice([140, 180, 220, 260], 180, 360, fill="#eef2f5")
    group = LABELS["group"][lang]
    d.text((265, 175), group, font=font(F_BOLD, 48), fill="white", anchor="ls")
    emoji(img, "❤️", (275 + font(F_BOLD, 48).getlength(group), 135), 46)
    members = {"en": "Ramesh, Priya, Sunita, Rahul, you", "hi": "रमेश, प्रिया, सुनीता, राहुल, आप"}[lang]
    d.text((265, 222), members, font=font(F_REG, 32), fill="#d8e2ea", anchor="ls")
    # message box at the bottom
    d.rounded_rectangle([25, H - 150, W - 160, H - 40], radius=55, fill="white")
    d.text((90, H - 72), LABELS["message"][lang], font=font(F_REG, 42), fill="#9a9a9a", anchor="ls")
    d.ellipse([W - 140, H - 150, W - 30, H - 40], fill="#2f7f6f")

    f_name, f_msg, f_time = font(F_BOLD, 32), font(F_REG, 40), font(F_REG, 28)
    bx0, pad, max_w = 40, 26, W - 190

    def small_bubble(sender, msg, colour, minute):
        """(height, draw function) for an ordinary short message."""
        lines = wrap(msg, f_msg, max_w - 2 * pad)
        w = max(f_name.getlength(sender), *(f_msg.getlength(l) for l in lines), 150) + 2 * pad + 90
        h = pad + 40 + len(lines) * 52 + 30

        def draw(y0):
            d.rounded_rectangle([bx0, y0, bx0 + w, y0 + h], radius=24, fill="white")
            d.text((bx0 + pad, y0 + pad + 28), sender, font=f_name, fill=colour, anchor="ls")
            y = y0 + pad + 40
            for l in lines:
                d.text((bx0 + pad, y + 40), l, font=f_msg, fill="#111111", anchor="ls")
                y += 52
            d.text((bx0 + w - pad, y0 + h - 16), f"9:{minute:02d} pm", font=f_time, fill="#8a8a8a", anchor="rs")
        return h, draw

    # the forwarded message
    tw = max_w - 2 * pad
    f_body, f_head = font(F_REG, size), font(F_BOLD, size)
    headline, body = split_headline(text)
    rows = [(l, f_head) for l in wrap(headline, f_head, tw)] + [(l, f_body) for l in wrap(body, f_body, tw)]
    photo_h = tw * 3 // 4
    fwd_h = int(pad + 44 + 50 + photo_h + 24 + len(rows) * size * 1.45 + 60)
    sender, fwd = LABELS["sender"][lang], LABELS["forwarded"][lang]

    def forwarded(y0):
        d.rounded_rectangle([bx0, y0, bx0 + max_w, y0 + fwd_h], radius=26, fill="white")
        y = y0 + pad
        d.text((bx0 + pad, y + 30), sender, font=f_name, fill=SENDER_COLOURS[4], anchor="ls")
        y += 44
        emoji(img, "↪️", (bx0 + pad, y + 2), 38)
        d.text((bx0 + pad + 50, y + 34), fwd, font=font(F_REG, 34), fill="#8a8a8a", anchor="ls")
        y += 50
        img.paste(cover(photo, tw, photo_h), (bx0 + pad, int(y)))
        y += photo_h + 24
        for line, f in rows:
            draw_words(d, (bx0 + pad, y + size * 1.05), line, f, "#111111", size)
            y += size * 1.45
        d.text((bx0 + max_w - pad, y0 + fwd_h - 22), "9:38 pm", font=f_time, fill="#8a8a8a", anchor="rs")

    # stack from the bottom up: reply, forwarded message, then older messages while they fit
    items = [small_bubble(n, m, SENDER_COLOURS[0], 39) for n, m in CHAT_AFTER[lang]]
    items = [(fwd_h, forwarded)] + items
    # Exactly two older messages in every image, so English and Hindi match.
    older = [small_bubble(n, m, SENDER_COLOURS[i % 4], 20 + 4 * i) for i, (n, m) in enumerate(CHAT_BEFORE[lang])][-2:]
    first_older = len(CHAT_BEFORE[lang]) - 2
    extra = ["9:41", "4G", "78%", group, members, sender, fwd, "9:38 pm", LABELS["message"][lang]]
    extra += [x for nm in CHAT_AFTER[lang] for x in nm] + ["9:39 pm"]
    y_bottom = H - 190
    tops = []
    for h, draw in reversed(items):
        tops.append(y_bottom - h)
        y_bottom -= h + 18
    for i, (h, draw) in reversed(list(enumerate(older))):
        if y_bottom - h < 380:
            break
        tops.append(y_bottom - h)
        items.insert(0, (h, draw))
        k = first_older + i
        extra += list(CHAT_BEFORE[lang][k]) + [f"9:{20 + 4 * k:02d} pm"]
        y_bottom -= h + 18
    tops = sorted(tops)
    for (h, draw), top in zip(items, tops):
        draw(top)
    # "Today" chip above the first visible message
    today = LABELS["today"][lang]
    ft = font(F_BOLD, 34)
    cw = ft.getlength(today)
    cy = tops[0] - 80
    if cy > 270:
        d.rounded_rectangle([(W - cw) / 2 - 30, cy, (W + cw) / 2 + 30, cy + 60], radius=18, fill="#d6e6f2")
        d.text(((W - cw) / 2, cy + 44), today, font=ft, fill="#4a5a6a", anchor="ls")
        extra.append(today)
    return img, extra


def flower(d, cx, cy, r, petal, centre):
    """A simple five-petal flower, drawn (no image assets needed)."""
    import math
    for k in range(5):
        a = k * 2 * math.pi / 5
        px, py = cx + r * 0.9 * math.cos(a), cy + r * 0.9 * math.sin(a)
        d.ellipse([px - r * 0.62, py - r * 0.62, px + r * 0.62, py + r * 0.62], fill=petal)
    d.ellipse([cx - r * 0.45, cy - r * 0.45, cx + r * 0.45, cy + r * 0.45], fill=centre)


def good_morning(text, lang, photo, size, rng):
    """'Good morning' greeting cards are among the most forwarded images in India."""
    W, H = 1080, 1350
    top, bottom = rng.choice([("#fff1c1", "#ffc6a8"), ("#ffe0ef", "#ffd9a0"), ("#e6f7d9", "#fff0b3")])
    img = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(img)
    t0, b0 = Image.new("RGB", (1, 1), top).getpixel((0, 0)), Image.new("RGB", (1, 1), bottom).getpixel((0, 0))
    for y in range(H):
        a = y / H
        d.line([(0, y), (W, y)], fill=tuple(round(t0[i] * (1 - a) + b0[i] * a) for i in range(3)))
    for cx, cy in [(70, 70), (1010, 70), (70, 1280), (1010, 1280), (180, 40), (900, 40)]:
        flower(d, cx, cy, rng.randint(38, 60), rng.choice(["#ff6f91", "#ff9671", "#f9c74f", "#e56b6f"]), "#ffd166")
    greet = LABELS["morning"][lang]
    fg = font(F_HEAD, 92)
    gw = fg.getlength(greet)
    d.text(((W - gw) / 2, 200), greet, font=fg, fill="#e85d04", anchor="ls", stroke_width=4, stroke_fill="white")
    emoji(img, "🌞", ((W - gw) / 2 - 110, 112), 90)
    emoji(img, "🌸", ((W + gw) / 2 + 20, 112), 90)
    ph = cover(photo, 760, 460)
    mask = Image.new("L", ph.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, ph.width, ph.height], radius=40, fill=255)
    d.rounded_rectangle([155, 245, 925, 715], radius=46, fill="white")
    img.paste(ph, (160, 250), mask)
    draw_claim(img, text, size, (70, 740, W - 70, H - 120), "#9d0208", "#3d0c02", highlight=("#ffffff", "#e85d04"))
    emoji(img, "🙏", (W / 2 - 100, H - 112), 60)
    emoji(img, "🌺", (W / 2 + 40, H - 112), 60)
    return img, [greet]


def notice(text, lang, photo, size, rng):
    """A text-heavy yellow 'NOTICE' poster with hazard stripes (no photo, no logos)."""
    W, H = 1080, 1350
    img = Image.new("RGB", (W, H), "#ffd60a")
    d = ImageDraw.Draw(img)
    for y0 in (0, H - 70):          # black and yellow hazard stripes
        d.rectangle([0, y0, W, y0 + 70], fill="#111111")
        for x in range(-70, W + 70, 70):
            d.polygon([(x, y0 + 70), (x + 35, y0 + 70), (x + 70, y0), (x + 35, y0)], fill="#ffd60a")
    label = LABELS["notice"][lang]
    fl = font(F_HEAD, 110)
    lw = fl.getlength(label)
    d.rectangle([60, 120, W - 60, 300], fill="#111111")
    d.text(((W - lw) / 2, 255), label, font=fl, fill="#ffd60a", anchor="ls")
    emoji(img, "⚠️", (100, 160), 100)
    emoji(img, "⚠️", (W - 200, 160), 100)
    d.rectangle([60, 330, W - 60, H - 110], outline="#111111", width=6)
    draw_claim(img, text, size, (100, 350, W - 100, H - 130), "#c1121f", "#111111", highlight=("#ffffff", "#c1121f"))
    return img, [label]


def social_post(text, lang, photo, size, rng, topic="health"):
    """Screenshot of a post on a generic social network (no real platform's design)."""
    W, H = 1080, 1350
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    av = cover(photo, 120, 120)
    m = Image.new("L", (120, 120), 0)
    ImageDraw.Draw(m).ellipse([0, 0, 120, 120], fill=255)
    img.paste(av, (40, 50), m)
    name = LABELS["account_" + topic][lang]
    fn = font(F_BOLD, 46)
    d.text((185, 100), name, font=fn, fill="#111111", anchor="ls")
    d.ellipse([195 + fn.getlength(name), 70, 231 + fn.getlength(name), 106], fill="#1d9bf0")
    d.text((185, 152), "@" + ("healthtips_daily" if topic == "health" else "moneyguru_official") + " · " + LABELS["ago"][lang],
           font=font(F_REG, 36), fill="#6b6b6b", anchor="ls")
    # post text, left aligned, then the photo, then engagement counts
    f_body = font(F_REG, size)
    f_head = font(F_BOLD, size)
    headline, body = split_headline(text)
    rows = [(l, f_head) for l in wrap(headline, f_head, W - 100)] + [(l, f_body) for l in wrap(body, f_body, W - 100)]
    y = 210
    for line, f in rows:
        d.text((50, y + size * 1.05), line, font=f, fill="#111111", anchor="ls")
        y += size * 1.42
    ph_h = H - int(y) - 160          # the photo fills the space left under the text
    ph = cover(photo, W - 100, ph_h)
    mask = Image.new("L", ph.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, ph.width, ph.height], radius=30, fill=255)
    img.paste(ph, (50, int(y) + 30), mask)
    yb = int(y) + 30 + ph_h + 70
    counts = ["12K", "4.3K", "892"]
    for i, (e, c) in enumerate(zip(["❤️", "🔁", "💬"], counts)):
        emoji(img, e, (60 + i * 300, yb - 42), 50)
        d.text((125 + i * 300, yb), c, font=font(F_REG, 38), fill="#6b6b6b", anchor="ls")
    d.line([(0, H - 4), (W, H - 4)], fill="#e6e6e6", width=4)
    return img, [name, "@" + ("healthtips_daily" if topic == "health" else "moneyguru_official"), LABELS["ago"][lang]] + counts


TEMPLATE_FUNCS = {"photo_post": photo_post, "news_card": news_card, "chat": chat,
                  "good_morning": good_morning, "notice": notice, "social_post": social_post}


def size_for(template, texts):
    if template == "photo_post":
        return fit(texts, 980, 1350 - 760 - 115)
    if template == "news_card":
        return fit(texts, 980, 1080 - 470 - 40)
    if template == "good_morning":
        return fit(texts, 940, 1350 - 740 - 120)
    if template == "notice":
        return fit(texts, 880, 1350 - 350 - 130, sizes=range(72, 27, -2))
    return 42   # chat and social apps use one fixed text size; the layout grows instead


# ---------------------------------------------------------------------------
# Forwarding (same rule as render_images.py, for any aspect ratio)
# ---------------------------------------------------------------------------
def forward_once(img):
    w, h = max(1, round(img.width * C.FORWARD_SHRINK)), max(1, round(img.height * C.FORWARD_SHRINK))
    buf = io.BytesIO()
    img.resize((w, h), Image.Resampling.BICUBIC).save(buf, format="JPEG", quality=C.FORWARD_JPEG_QUALITY)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="every claim instead of the pilot set")
    args = ap.parse_args()
    with open(C.CLAIMS_CSV, encoding="utf-8") as f:
        claims = {c["id"]: c for c in csv.DictReader(f)}
    ids = sorted(claims) if args.all else PILOT_CLAIMS
    forwards = FULL_FORWARDS if args.all else PILOT_FORWARDS
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, cid in enumerate(ids):
        photo_path = BACKGROUNDS / f"{cid}.png"
        if not photo_path.exists():
            print(f"{cid}: no background photo, skipped (run make_backgrounds.py)")
            continue
        photo = Image.open(photo_path).convert("RGB")
        texts = {lang: claims[cid][C.LANG_COLUMN[lang]].strip() for lang in C.LANGS}
        for template in (templates_for(index) if args.all else PILOT_TEMPLATES):
            size = size_for(template, list(texts.values()))
            for lang, text in texts.items():
                # same seed for en and hi: identical colours and wallpaper
                rng = random.Random(f"{C.SEED}-{cid}-{template}")
                if template == "social_post":
                    img, extra = social_post(text, lang, photo, size, rng, topic=claims[cid]["topic"])
                else:
                    img, extra = TEMPLATE_FUNCS[template](text, lang, photo, size, rng)
                cur, step = img, 0
                for n in forwards:
                    while step < n:
                        cur, step = forward_once(cur), step + 1
                    condition = "clean" if n == 0 else f"fwd{n}"
                    image_id = f"{cid}_{lang}_{template}_{condition}"
                    path = OUT_DIR / f"{image_id}.{'png' if n == 0 else 'jpg'}"
                    if n == 0:
                        cur.save(path, format="PNG")
                    else:
                        cur.save(path, format="JPEG", quality=C.FORWARD_JPEG_QUALITY)
                    rows.append({"image_id": image_id, "claim_id": cid, "topic": claims[cid]["topic"],
                                 "lang": lang, "template": template, "condition": condition,
                                 "n_forwards": n, "path": str(path.relative_to(C.ROOT)),
                                 "width": cur.width, "height": cur.height, "font_size": size,
                                 "n_chars": len(text), "extra_text": " | ".join(extra)})
        print(f"{cid}: done")
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} images to {OUT_DIR.relative_to(C.ROOT)}/ and {MANIFEST.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
