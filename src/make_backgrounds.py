"""
Background photos for the realistic templates (render_realistic.py).

Real forwards usually put the text on or next to a photo. Stock photos come
with licences, and photos of real people raise consent questions, so these
are generated once with an image model and saved in data/backgrounds/.
The prompts ask for no text, no logos and no recognisable faces, so the only
text in the final images is the text we draw (and therefore know exactly).

Usage:  python src/make_backgrounds.py            (skips photos that already exist)
"""
import base64
import re

import config as C
import openrouter as OR

IMAGE_MODEL = "google/gemini-2.5-flash-image"   # about $0.04 per photo
OUT = C.DATA / "backgrounds"

STYLE = ("Realistic, slightly amateur smartphone photo, natural colours, taken in India. "
         "Absolutely no text, letters, numbers, logos or watermarks anywhere. "
         "No recognisable faces. Square composition.")
PROMPTS = {
    # health
    "H01": "A steaming steel tumbler and a glass of hot water on a kitchen counter in the morning light.",
    "H02": "A few peeled raw garlic cloves on a small steel plate beside a glass of water, kitchen table.",
    "H03": "A steel bowl of steaming hot water on a table with a towel folded next to it, steam rising.",
    "H04": "A cup of golden turmeric milk with a pinch of black pepper beside it on a wooden tray.",
    "H05": "A child's small hands holding a smartphone on a bed at night, face not visible, screen glow.",
    "H06": "A glass of warm lemon water with lemon halves and a small bowl of pink rock salt.",
    "H07": "A steel thali with leftover rice and dal and a glass of ice-cold water with condensation.",
    "H08": "A strip of plain unlabelled tablets and a box of tissues on a bedside table.",
    "H09": "Long wet black hair spread on a pillow in a dim bedroom, no face visible.",
    "H10": "A bowl of vegetable curry inside an open microwave oven in an Indian kitchen.",
    "H11": "A small steel pot of coconut oil with curry leaves floating in it, onion halves beside it.",
    "H12": "Several glasses of plain water lined up on a table next to an empty plate.",
    "H13": "Fresh green papaya leaves and a small glass of green leaf juice on a steel plate.",
    "H14": "Child's cotton socks on a bed with a few onion slices beside them, soft lamp light.",
    "H15": "A box of assorted Indian sweets (barfi, laddoo) on a festive tablecloth with diyas.",
    "H16": "A tall steel jug and several glasses of water on a dining table in the morning.",
    "H17": "A cup of black coffee and a lemon cut in half on a bedside table at night.",
    "H18": "A small jar of golden honey with a dropper and a pair of reading glasses on a table.",
    "H19": "Bare feet walking on green grass wet with morning dew in a park.",
    "H20": "A clay bowl of thick white curd on a dining table at night under warm light.",
    # money
    "M01": "A hand holding a mobile phone above a table with a blurred bank passbook and a plain debit card.",
    "M02": "A small pile of gold coins next to a laptop showing a blurred rising graph, on a wooden desk.",
    "M03": "School bags and stacked notebooks on a classroom desk, sunlight through a window.",
    "M04": "Shiny gold bangles and a gold chain on a red velvet jewellery tray.",
    "M05": "A long queue of people seen from behind outside a bank building, early morning.",
    "M06": "A laptop on a desk showing a blurred candlestick stock chart going up, cup of tea beside it.",
    "M07": "A hand holding a smartphone showing a blurred celebration confetti screen, no readable text.",
    "M08": "A single golden coin standing on its edge on a dark table with dramatic light.",
    "M09": "The closed glass door of a bank branch with a blurred interior, evening light.",
    "M10": "A woman's hands holding a smartphone on a sofa at home, face not visible.",
    "M11": "A desk with blurred paperwork, a calculator and a pen, office light.",
    "M12": "A new closed laptop on a table next to a graduation cap.",
    "M13": "An old electricity meter box on a wall in an Indian apartment corridor, a bulb glowing.",
    "M14": "A hand holding a smartphone near a shop counter with a blurred payment screen.",
    "M15": "A man's hands holding a calculator over a desk with blurred papers and a laptop.",
    "M16": "A family's hands stacked together on a table with a blurred insurance file nearby.",
    "M17": "A hand holding a smartphone to scan a plain QR sticker at a small Indian shop counter, blurred background.",
    "M18": "A hand holding a smartphone with a blurred loan app screen, cup of tea on the table.",
    "M19": "A piggy bank made of clay on a desk beside a small potted plant.",
    "M20": "Several smartphones lying on a table, their screens glowing, no readable text.",
}


def generate(claim_id, prompt):
    body_messages = [{"role": "user", "content": f"{prompt} {STYLE}"}]
    import requests
    r = requests.post(C.OPENROUTER_URL, timeout=180, headers={"Authorization": f"Bearer {OR.api_key()}"},
                      json={"model": IMAGE_MODEL, "messages": body_messages, "modalities": ["image", "text"],
                            "usage": {"include": True}})
    r.raise_for_status()
    data = r.json()
    url = data["choices"][0]["message"]["images"][0]["image_url"]["url"]
    raw = base64.b64decode(re.sub(r"^data:image/\w+;base64,", "", url))
    path = OUT / f"{claim_id}.png"
    path.write_bytes(raw)
    return (data.get("usage") or {}).get("cost", 0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0.0
    for cid, prompt in PROMPTS.items():
        if (OUT / f"{cid}.png").exists():
            continue
        total += generate(cid, prompt) or 0
        print(f"{cid}: done")
    print(f"Spent ${total:.3f}")


if __name__ == "__main__":
    main()
