"""
Step 2: free OCR baseline with Tesseract.

Reads every image in data/manifest.csv and saves what Tesseract reads to
results/raw/tesseract.csv (one row per image).

Languages:
  English images -> 'eng'
  Hindi images   -> 'hin+eng'. Real Hindi forwards mix in Latin-script words
                    (KYC, UPI, WhatsApp), and so do ours, so Tesseract gets
                    both alphabets. The vision models get no such hint.

We feed Tesseract the image exactly as a recipient would receive it (no
upscaling or cleaning), because the vision models also get the raw image.

Run:  python src/run_ocr.py
"""
import csv

import pandas as pd
import pytesseract
from PIL import Image

import config as C

OUT = C.RAW / "tesseract.csv"
TESS_LANG = {"en": "eng", "hi": "hin+eng", "gu": "guj+eng", "hi-Latn": "eng"}
# --psm 6: "assume a single uniform block of text", which is what a forward card is.
TESS_CONFIG = f'--tessdata-dir "{C.TESSDATA_DIR}" --psm 6'


def main():
    manifest = pd.read_csv(C.MANIFEST_CSV)
    C.RAW.mkdir(parents=True, exist_ok=True)

    done = set()
    if OUT.exists():
        done = set(pd.read_csv(OUT)["image_id"])

    new_file = not OUT.exists()
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "tess_lang", "text"])
        if new_file:
            writer.writeheader()
        todo = manifest[~manifest["image_id"].isin(done)]
        for i, row in enumerate(todo.itertuples(), 1):
            img = Image.open(C.ROOT / row.path)
            text = pytesseract.image_to_string(img, lang=TESS_LANG[row.lang], config=TESS_CONFIG)
            writer.writerow({"image_id": row.image_id, "tess_lang": TESS_LANG[row.lang],
                             "text": " ".join(text.split())})   # collapse line breaks
            if i % 50 == 0:
                print(f"{i}/{len(todo)}")
    print(f"Tesseract done. {len(manifest)} images in {OUT.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
