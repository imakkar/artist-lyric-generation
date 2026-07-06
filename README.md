# Controllable Artist-Style Lyric Generation

A neural language model that generates original song lyrics in the voice of
a user-selected recording artist. The user supplies a prompt and picks an
artist from a fixed roster; the model returns a multi-line continuation
styled to that artist. Stylistic control comes from prepending an
artist-conditioning token (e.g. `<artist=drake>`) to every training
sequence, so a single shared model learns to switch styles by tag.

This repo covers **Milestone 2** of the project: the n-gram baseline and
LSTM/BiLSTM sequence model. Transformer fine-tuning (GPT-2 small) is
scoped for Milestone 3.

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

| Artist | Primary genre | Sample count (10% scan) | Est. full-dataset count | Final subset |
|---|---|---|---|---|
| Drake | Rap/Hip-Hop | 248 | ~2,480 | *(filled after Phase 1 run)* |
| Kendrick Lamar | Rap/Hip-Hop (conscious) | 149 | ~1,490 | |
| The Weeknd | R&B/Pop | 85 | ~850 | |
| Taylor Swift | Pop/Country | 74 | ~740 | |
| Coldplay | Rock | 82 | ~820 | |

Artists considered and dropped: Eminem, Kanye West, Rihanna, Beyoncé,
Arctic Monkeys, Ed Sheeran, Adele (redundant genre coverage with the chosen
roster), Morgan Wallen, Luke Combs (country — too thin in this dataset to
reliably reach the per-artist target).

### Final subset size
*(to be filled in after the filtering pipeline runs — target ~150–250
songs/artist, ~750–1,250 songs total)*

### Preprocessing
Lowercase, strip structural tags (e.g. `[Chorus]`), punctuation
normalization, prepend artist-conditioning token, train/val/test split.
See `src/clean_lyrics.py`.

### Target evaluation benchmarks
- **Perplexity:** target the LSTM/BiLSTM model to beat the n-gram baseline
  by a meaningful margin (baseline perplexity typically very high for
  n-grams on natural language; targeting a substantial relative
  improvement, finalized once baseline numbers are in)
- **BLEU / ROUGE:** measured in M3 against held-out same-artist lyrics
- **Artist-conditioning check:** an auxiliary classifier (M3) should predict
  the conditioned artist above chance rate for generated samples

## Methods

| Model | Library | Role |
|---|---|---|
| N-gram (per-artist) | NLTK | Baseline |
| LSTM / BiLSTM (artist-conditioned) | TensorFlow/Keras | M2 primary model |
| GPT-2 small (fine-tuned, artist-conditioned) | Hugging Face Transformers | M3 |

**Why this ladder:** each stage answers a different question about how much
modeling capacity is needed to capture artist style. The n-gram baseline
establishes a floor; the LSTM/BiLSTM tests whether learned distributed
representations and longer context improve conditioning; the Transformer
(M3) tests whether attention and pretraining meaningfully beat both.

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

## Status
- [x] Artist roster locked (data-driven)
- [ ] Dataset filtered and cleaned
- [ ] EDA notebook
- [ ] N-gram baseline trained + evaluated
- [ ] LSTM/BiLSTM trained + evaluated
- [ ] M3: Transformer fine-tuning + full evaluation (next milestone)
