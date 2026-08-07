# Controllable Artist-Style Lyric Generation

A neural language model that generates original song lyrics in the voice of
a user-selected recording artist. The user supplies a prompt and picks an
artist from a fixed roster; the model returns a multi-line continuation
styled to that artist. Stylistic control comes from prepending an
artist-conditioning token (e.g. `<artist=drake>`) to every training
sequence, so a single shared model learns to switch styles by tag.

This repo covers the full semester's technical work: the n-gram baseline,
the LSTM/BiLSTM sequence model, and the evaluation suite built for it
(BLEU/ROUGE, an auxiliary artist-recognition classifier, and a controlled
vocabulary-size ablation study). A fine-tuned Transformer (GPT-2 small)
was proposed as a third model but was deliberately not built this
semester in favor of deeper evaluation of the two models that were —
see the Final Report for the reasoning and a concrete plan for what that
model would need to do differently.

## Data

**Source:** [Genius Song Lyrics dataset](https://www.kaggle.com/datasets/carlosgdcj/genius-song-lyrics-with-language-information)
(Kaggle), accessed via its [Hugging Face mirror](https://huggingface.co/datasets/sebastiandizon/genius-song-lyrics)
to avoid requiring Kaggle API credentials. ~5M+ songs with artist, genre
tag, year, views, and lyrics.

### Artist selection criteria
1. Minimum ~150 estimated English-language songs in the full dataset
   (verified via representative byte-range sampling of the raw file before
   committing to a full download/filter pass)
2. Genre coverage — candidates chosen to span multiple distinct primary
   genres rather than clustering in one
3. Where two artists share a genre (rap), they represent contrasting
   subgenres for more interesting stylistic contrast

### Genre balance

Dominant genre tag per artist, measured directly on the final 250-song
subset (each song in the source dataset carries its own genre tag, so this
reflects real observed tag distribution, not an assumption):

| Artist | Dominant tag (count / 250) | Sample count (10% scan, pre-filter) | Final subset |
|---|---|---|---|
| Drake | rap (234) | 248 | 250 |
| Kendrick Lamar | rap (239) | 149 | 250 |
| The Weeknd | rb (173) | 85 | 250 |
| Taylor Swift | country (170) | 74 | 250 |
| Coldplay | rock (163) | 82 | 250 |

Artists considered and dropped: Eminem, Kanye West, Rihanna, Beyoncé,
Arctic Monkeys, Ed Sheeran, Adele (redundant genre coverage with the chosen
roster), Morgan Wallen, Luke Combs (country — too thin in this dataset to
reliably reach the per-artist target).

### Final subset size
**1,250 songs total — exactly 250 per artist** (capped at 250/artist by
design; the full dataset contains substantially more for each, so this cap
controls training time and keeps the corpus balanced across artists).
Vocabulary size after cleaning: **18,269 words overall**, ranging from
2,928 (Coldplay) to 11,366 (Kendrick Lamar) per artist — rap lyrics are
lexically denser than the other genres in this sample, consistent with
average song length (Coldplay ~198 words/song vs. Kendrick Lamar ~643
words/song).

### Preprocessing
Lowercase, strip structural tags (e.g. `[Chorus]`), punctuation
normalization, prepend artist-conditioning token, train/val/test split.
See `src/clean_lyrics.py`.

### Evaluation benchmarks — achieved (M2)

| Artist | N-gram perplexity (baseline) | LSTM perplexity | BiLSTM perplexity |
|---|---|---|---|
| Drake | 5,520.33 | 186.00 (overall, shared model) | 189.63 (overall, shared model) |
| Kendrick Lamar | 7,102.99 | " | " |
| The Weeknd | 2,174.58 | " | " |
| Taylor Swift | 2,618.34 | " | " |
| Coldplay | 1,572.45 | " | " |

The n-gram baseline is trained **per artist** (one small model each), so
its perplexity is reported per artist. The LSTM/BiLSTM is a **single
shared model conditioned on the artist tag**, so it reports one overall
test perplexity across all artists together — this is the actual
controllable-generation mechanism the project is built around.

**Result:** the LSTM/BiLSTM improves roughly **10–40x** over the n-gram
baseline (perplexity 186–190 vs. 1,572–7,103), confirming that a shared,
learned representation captures artist-conditioned lyric structure far
better than sparse per-artist n-gram counts. Interestingly, **BiLSTM
(189.63) did not outperform the unidirectional LSTM (186.00)** — likely
because this is a generation task (inherently left-to-right) and the
corpus (1,250 songs) is small enough that BiLSTM's extra parameters
didn't have enough data to pay off. This is a legitimate, useful negative
result rather than a bug.

**Qualitative observations (see `results/lstm_results.json` and
`results/bilstm_results.json` for full samples):** both models sometimes
fall into repetition loops (e.g. "i know what you want i know what you
want...") or degrade into repeated `<UNK>` tokens for sparser-vocabulary
artists (Kendrick Lamar, Coldplay) — a classic symptom of greedy
(argmax) decoding combined with a small training corpus. This is flagged
here as a known limitation to revisit in M3 (e.g. via top-k/nucleus
sampling) rather than something masked in the results.

**BLEU / ROUGE and the auxiliary artist-conditioning classifier** were
added in M3, evaluated against held-out same-artist lyrics.

## Methods

| Model | Library | Role |
|---|---|---|
| N-gram (per-artist) | NLTK | Baseline |
| LSTM / BiLSTM (artist-conditioned) | TensorFlow/Keras | Primary models, trained + fully evaluated |
| GPT-2 small (fine-tuned, artist-conditioned) | Hugging Face Transformers | Not built — scoped as Future Work (see Final Report) |

**Why this ladder:** each stage answers a different question about how much
modeling capacity is needed to capture artist style. The n-gram baseline
establishes a floor; the LSTM/BiLSTM tests whether learned distributed
representations and longer context improve conditioning. A fine-tuned
Transformer was the natural next rung, but rather than build it under
time pressure I chose to spend the remaining time on deeper evaluation
of the two models I already had (BLEU/ROUGE, an artist-recognition
classifier, and a vocabulary-size ablation) — the Final Report's
Conclusion and Future Work section uses those results to lay out
specifically what a Transformer would need to do differently
(subword/BPE tokenization, self-attention, pretraining) to be worth
building.

## Repo structure
```
data/           # processed, artist-conditioned lyric subset (raw data gitignored)
notebooks/      # EDA and experiment notebooks
src/            # reusable pipeline code (cleaning, models, eval)
results/        # metrics, sample generations
```

## Setup
```bash
pip install -r requirements.txt
python src/build_dataset.py   # pulls + filters the lyric subset
```

## Demo
Generate an artist-conditioned lyric continuation from a trained model:
```bash
python src/generate_demo.py --artist drake --prompt "started from the bottom"
python src/generate_demo.py --artist coldplay --prompt "lights will guide you home" --model bilstm --words 15
```
Or run with no arguments for an interactive prompt loop. Choose `--model lstm` (default) or `--model bilstm`.

## Status
- [x] Artist roster locked (data-driven)
- [x] Dataset filtered and cleaned (1,250 songs, 250/artist)
- [x] EDA notebook (`notebooks/eda.ipynb`)
- [x] N-gram baseline trained + evaluated
- [x] LSTM/BiLSTM trained + evaluated
- [x] M3: BLEU/ROUGE evaluation (`src/eval_bleu_rouge.py`)
- [x] M3: Auxiliary artist-conditioning classifier (`src/eval_artist_classifier.py`)
- [x] M3: Vocabulary-size ablation study (`src/ablation_vocab_size.py`)
- [x] M3: Report submitted
- [x] M4: Final report, report figures (`src/make_report_charts.py`), interactive generation demo (`src/generate_demo.py`), and repo cleanup
- [ ] Transformer (GPT-2 small) fine-tuning — deliberately scoped as Future Work rather than built this semester (see Final Report)

## Milestone 3 Results Summary

| Metric | LSTM | BiLSTM |
|---|---|---|
| Perplexity | 186.00 | 189.63 |
| Overall BLEU | 0.0087 | 0.0025 |
| ROUGE-1 (avg across artists) | 0.0959 | 0.1338 |
| Artist-recognition rate | 18% | 27% |

An ablation study testing a larger LSTM vocabulary (16,200 vs. 8,000 words)
found it eliminates `<UNK>`-token collapse entirely (177 → 0 tokens across
25 samples) but nearly doubles perplexity (186 → 370) and has a mixed
effect on artist recognizability (improves 3 of 5 artists, hurts 2). Full
methodology, error analysis, and discussion are in the Milestone 3 report
(submitted separately as a PDF per course requirements, not included in
this repo).

## Milestone 4 — Final Report

The final report (`Milestone_4_Final_Report.docx`, in the parent `Project/`
folder) pulls together the full project arc: data pipeline, both models,
the M3 evaluation suite, and a discussion of what worked, what didn't, and
what a follow-on Transformer would need to do differently. The three
comparison figures in that report (`results/fig1_perplexity.png`,
`fig2_bleu_rouge.png`, `fig3_recognition_rate.png`) are generated directly
from the saved result JSONs by `src/make_report_charts.py` — no numbers in
the report or the charts are hand-entered.
