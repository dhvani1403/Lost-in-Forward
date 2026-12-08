#!/usr/bin/env bash
# One-time setup on macOS (Homebrew). Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

# 1. System programs: Tesseract OCR, and FriBiDi, which Pillow needs to draw Hindi correctly.
brew install tesseract fribidi

# 2. Python environment
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# 3. Fonts (free, SIL Open Font License) and Tesseract language models
B=https://github.com/notofonts/notofonts.github.io/raw/main/fonts
mkdir -p fonts tessdata
[ -f fonts/NotoSans-Bold.ttf ] || curl -fL "$B/NotoSans/hinted/ttf/NotoSans-Bold.ttf" -o fonts/NotoSans-Bold.ttf
[ -f fonts/NotoSansDevanagari-Bold.ttf ] || curl -fL "$B/NotoSansDevanagari/hinted/ttf/NotoSansDevanagari-Bold.ttf" -o fonts/NotoSansDevanagari-Bold.ttf
[ -f fonts/NotoSansGujarati-Bold.ttf ] || curl -fL "$B/NotoSansGujarati/hinted/ttf/NotoSansGujarati-Bold.ttf" -o fonts/NotoSansGujarati-Bold.ttf
# Fonts for the realistic templates (render_realistic.py). The repo ships the exact files used;
# these downloads only fill in missing ones, and a newer emoji font can change emoji pixels slightly.
G=https://github.com/google/fonts/raw/main/ofl
for f in mukta/Mukta-ExtraBold mukta/Mukta-Regular hind/Hind-Bold hind/Hind-Regular; do
  [ -f "fonts/$(basename $f).ttf" ] || curl -fL "$G/$f.ttf" -o "fonts/$(basename $f).ttf"
done
[ -f fonts/NotoColorEmoji.ttf ] || curl -fL "$G/notocoloremoji/NotoColorEmoji-Regular.ttf" -o fonts/NotoColorEmoji.ttf
for l in eng hin guj; do
  [ -f tessdata/$l.traineddata ] || curl -fL "https://github.com/tesseract-ocr/tessdata_best/raw/main/$l.traineddata" -o tessdata/$l.traineddata
done

# 4. Check Hindi shaping. Must print True, otherwise Hindi images are drawn wrong.
.venv/bin/python -c "from PIL import features; print('Hindi shaping (raqm):', features.check('raqm'))"
