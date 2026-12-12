# Lost in the Forward

A lot of health and money misinformation in India moves as images in WhatsApp-style group chats, and every time someone saves and re-sends an image the app shrinks it and compresses it again. Fact-checking tools increasingly hand these images to a vision-language model and trust whatever text it reads back. I wanted to know how many forwards it takes before that reading goes wrong, whether it goes wrong sooner for Hindi than for English, and whether the model's own confidence warns you when it does.

To answer that I built a small, controlled image pipeline: 40 false claims, each rendered in English and Hindi inside formats that look like real forwards, degraded one forward at a time, and read by four vision-language models and Tesseract.

**Live site:** [lost-in-forward.vercel.app](https://lost-in-forward.vercel.app), an interactive explorer with every image and every model answer, plus a longer [write-up](https://lost-in-forward.vercel.app/writeup.html). Both are static pages in [`docs/`](docs/).

![One news card in English and Hindi after 0, 14, 18 and 22 forwards](docs/figures/forwards.png)

## What I found

On the original images every vision model reads both languages almost perfectly. After 18 forwards, when the image is 162 pixels wide, English is still read with at most 1.5% of characters wrong. The same claims in Hindi come back 21–49% wrong, depending on the model. Devanagari loses its fine detail first: the headline bar joining the letters and the small vowel marks above and below them.

| Mean character error rate at 18 forwards | English | Hindi | Hindi − English (95% CI) |
|---|---:|---:|---:|
| Gemma 3 27B | 1.5% | 47.0% | +45 pts (43–48) |
| Qwen3-VL 30B | 1.0% | 49.1% | +48 pts (45–51) |
| Gemini 3.5 Flash-Lite | 0.1% | 21.1% | +21 pts (16–25) |
| Claude Haiku 5.5 | 0.5% | 43.0% | +42 pts (38–47) |
| Tesseract 5 | 81.2% | 90.8% | +10 pts (8–11) |

The format matters about as much as the model. Chat screenshots and social posts, where the claim is set smallest, lose Hindi first (82% error on chat screenshots at 18 forwards, against 12% on notices).

"18 forwards" only means something for my images, so I also measured the gap in letter size: the font size of the claim, in pixels, in the image the model actually received. The table gives the size at which half the images are still read well.

| Letter size needed | English | Hindi | Hindi ÷ English (95% CI) |
|---|---:|---:|---:|
| Gemma 3 27B | 6.3 px | 10.8 px | 1.71 (1.64–1.79) |
| Qwen3-VL 30B | 5.8 px | 12.6 px | 2.18 (2.06–2.30) |
| Gemini 3.5 Flash-Lite | 4.0 px | 7.4 px | 1.82 (1.70–1.95) |
| Claude Haiku 5.5 | 5.5 px | 9.5 px | 1.74 (1.64–1.83) |

Every model needs Hindi letters roughly twice as large as English ones.

The part I find most worrying is confidence. At 22 forwards Gemma was confident (80 or above) and wrong on 92% of the Hindi images, and Qwen on 72%. Claude Haiku never was. When it couldn't read the image it said so or gave a low confidence. Filtering on confidence doesn't fix the first two: if you keep only answers with confidence of 80 or more on the forwarded images, Gemma still passes 97% of its Hindi answers and 55% of those are wrong. The misreadings are also fluent: models write grammatical Hindi that says something else, and in English they keep the words but change the numbers (₹15,490 became ₹15,400, ₹150 became ₹50, each with confidence 95).

Enlarging the image before sending it gets some of this back for two models. I enlarged the 120 Hindi images at 18 forwards four times, which adds no information, and asked again: Qwen's error fell from 49% to 30% and Haiku's from 43% to 32%, while Gemma and Gemini barely changed. So part of the failure is in how some models take in small images, but most of the Hindi gap stays.

## Method

**Rendering Indic text correctly.** Devanagari needs text shaping: conjuncts, vowel signs that are drawn before the consonant they follow, the nukta. Without shaping, every Hindi image would be broken before any degradation. I render with Pillow on libraqm (HarfBuzz and FriBiDi), split each line into script runs so mixed lines like `AIIMS के डॉक्टरों` and `₹2,50,000` each get the right Noto font, and wrap on the shaped width rather than on character counts.

**Six formats, controlled pairs.** The claims are set in six templates modelled on common forwards: a photo with a caption, a TV-style news card, a family group-chat screenshot, a good-morning card, an official-looking notice and a social post. Background photos were generated once with prompts that forbid text and recognisable faces, so the only text in an image is text I placed and can score. The English and Hindi versions of a claim in a format share the photo, layout, font size and surrounding text, so the script is the only thing that changes. Each claim appears in three formats, giving 40 claims × 2 languages × 3 formats × 4 forward levels = 960 images.

**Simulating a forward.** One forward is a bicubic resize to 0.9 of the current width followed by JPEG at quality 60, applied repeatedly from 1080 px. This is a stand-in for what chat apps do, not a copy of any one app. Shrinking does the damage; re-encoding at a fixed size changes little after the first few rounds. Images are tested at 0, 14, 18 and 22 forwards (1080, 247, 162 and 106 px wide).

**Reading and understanding, scored separately.** Each model gets one prompt and returns JSON with a transcription, the main claim as one English sentence, a 0–100 confidence that the transcription is exact, and whether the image was readable.
- Reading is character error rate against the text I rendered. The claim is located inside the full transcription with a semi-global edit distance, so copying the chat header or a news ticker isn't penalised. Both strings are normalised first: NFC, Devanagari digits to ASCII, nukta and chandrabindu variants folded, punctuation and spaces removed.
- I also check whether every number in the claim survives, because in a money scam the number is the claim.
- Understanding is judged by GPT-4.1 mini, a different model family from the ones being tested, as correct, partly correct or wrong. A second judge (DeepSeek V3.2) relabelled 210 answers sampled evenly across the three labels. The two agree on 94% of correct-versus-not calls (κ = 0.86).
- "Confidently wrong" means confidence ≥ 80 and either more than 30% of characters wrong or the claim judged wrong.

**Statistics.** The unit is the claim. A claim's value at each forward level is the mean over its three formats, and intervals come from resampling the 40 claims 2,000 times, with English and Hindi resampled together so the gap has its own paired interval. Confidence is evaluated as a detector of misreading with AUROC.

**Letter size and the confidence filter.** Letter size is the claim's font size at 1080 px scaled by the width of the image sent. For each model and language I fit a logistic curve of "read well" (CER ≤ 10%) on the log of letter size, using the forwarded images, and bootstrap the Hindi/English ratio over claims. Tesseract is left out because it misreads many of the originals and has no clean threshold. The confidence filter is computed on the 360 forwarded images per language.

**Checks.** The Hindi−English gap at 18 forwards stays above zero for every vision model when I drop the spelling normalisation, split by topic or by claim length, or look at each format on its own. The smallest gap is about 1 point (Gemini on notices); Gemini reads Hindi nearly as well as English on the four large-text formats and loses it on the two small-text ones.

## Limitations

The forwarding model is a controlled dial, not a reproduction of a real app's pipeline, so the forward counts matter less than the ordering between languages. The six formats are my own designs and real forwards are more varied. The Hindi translations keep the numbers identical to the English but haven't been checked by a panel of native speakers. I ran one prompt and one sample per image, and I haven't hand-labelled the judge's decisions yet.

The project started with plain text cards, including Gujarati and Hindi in Latin letters, to get the rendering and forwarding right. Those runs aren't part of the results here.

## Running it

```bash
./setup.sh                                 # Tesseract, FriBiDi, Python packages, fonts (macOS / Homebrew)
echo "OPENROUTER_API_KEY=..." > .env       # git-ignored

python src/render_realistic.py --all       # the 960 images
python src/run_ocr.py                      # Tesseract
python src/run_vlm.py --estimate           # cost estimate, no key needed
python src/run_vlm.py                      # vision models (answers are cached and never requested twice)
python src/judge.py run
python src/judge.py second
python src/score.py
python src/final_results.py                # bootstrap, AUROC, checks -> results_final/
python src/run_upscale.py                  # optional: the enlarging test (120 images, about $0.18)
python src/run_upscale.py --score
python src/extra_analysis.py               # letter-size thresholds, confidence filter
python src/make_figures.py
python src/build_site.py && python src/build_writeup.py
```

All model calls go through OpenRouter at temperature 0. The calls behind the main results cost $1.88, and the enlarging test another $0.18.

```
src/
  render_images.py       text shaping and per-script font runs
  render_realistic.py    the six formats and the forwarding chain
  make_backgrounds.py    background photos (generated once, saved in data/backgrounds/)
  run_ocr.py, run_vlm.py, judge.py, openrouter.py
  score.py               CER, number recall, confidently wrong
  final_results.py       bootstrap, AUROC, checks
  extra_analysis.py      letter-size thresholds, confidence as a filter
  run_upscale.py         the enlarging test
  make_figures.py, build_site.py, build_writeup.py
results_real/            raw answers and per-image scores
results_final/           tables behind every number in the write-up
docs/                    the site
```

Every claim in these images is false and was written for this study. The images are research material.
