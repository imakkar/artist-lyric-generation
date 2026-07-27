"""
M3: Ablation study -- does raising the LSTM's vocabulary cap reduce the
<UNK>-token collapse and poor artist-recognizability identified for
lexically dense artists (Drake, Kendrick Lamar) in M2/M3?

Baseline (M2): vocab_size=8000 (out of ~16,165 actual training vocab words)
Ablation:      vocab_size=16200 (effectively uncapped)

Everything else (architecture, epochs, batch size, train/test split) is
held identical to isolate the effect of this one change.
"""
import json
import sys

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "src")
from clean_lyrics import prepare_sequence, clean_lyrics, artist_tag
from lstm_model import build_tokenizer, make_sequences, build_lstm_model, perplexity
from eval_common import generate_continuation_only, SEQ_LEN

ABLATION_VOCAB_SIZE = 16200
EPOCHS = 5
BATCH_SIZE = 64
ARTISTS = ["Drake", "Kendrick Lamar", "The Weeknd", "Taylor Swift", "Coldplay"]


def main():
    df = pd.read_csv("data/raw_artist_subset.csv")
    df["sequence"] = df.apply(lambda r: prepare_sequence(r["artist"], r["lyrics"]), axis=1)
    df = df[df["sequence"].str.split().str.len() > SEQ_LEN]
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    print(f"Building tokenizer with vocab_size={ABLATION_VOCAB_SIZE} (baseline was 8000)", flush=True)
    tokenizer = build_tokenizer(train_df["sequence"].tolist(), vocab_size=ABLATION_VOCAB_SIZE)
    vocab_size = min(len(tokenizer.word_index) + 1, tokenizer.num_words or len(tokenizer.word_index) + 1)
    print(f"Actual model vocab size: {vocab_size}", flush=True)

    X_train, y_train = make_sequences(train_df["sequence"].tolist(), tokenizer, SEQ_LEN)
    X_test, y_test = make_sequences(test_df["sequence"].tolist(), tokenizer, SEQ_LEN)

    model = build_lstm_model(vocab_size, SEQ_LEN, bidirectional=False)
    model.fit(X_train, y_train, validation_data=(X_test, y_test),
              epochs=EPOCHS, batch_size=BATCH_SIZE)

    ppl = perplexity(model, X_test, y_test)
    print(f"\nAblation LSTM (vocab={ABLATION_VOCAB_SIZE}) perplexity: {ppl:.2f}", flush=True)
    print("Baseline LSTM (vocab=8000) perplexity:      185.99", flush=True)

    # Reuse the exact same prompts from the BLEU/ROUGE eval for a fair, apples-to-apples
    # comparison against the baseline model's generations.
    with open("results/bleu_rouge_results.json") as f:
        bleu_rouge = json.load(f)

    samples = {}
    unk_counts = {"baseline": 0, "ablation": 0}
    for artist in ARTISTS:
        tag = artist_tag(artist)
        gens = []
        for record in bleu_rouge["lstm"][artist]["generations"][:5]:  # 5 samples/artist for inspection
            generated = generate_continuation_only(
                model, tokenizer, tag, record["prompt"], seq_len=SEQ_LEN, max_new_tokens=20
            )
            gens.append({"prompt": record["prompt"], "generated": generated})
            unk_counts["ablation"] += generated.split().count("<UNK>")
            unk_counts["baseline"] += record["generated"].split().count("<UNK>")
        samples[artist] = gens
        print(f"[{artist}] ablation sample: {gens[0]['generated']}", flush=True)

    print(f"\n<UNK> token count (5 samples/artist, 25 total):", flush=True)
    print(f"  Baseline (vocab=8000):  {unk_counts['baseline']}", flush=True)
    print(f"  Ablation (vocab={ABLATION_VOCAB_SIZE}): {unk_counts['ablation']}", flush=True)

    # Re-run the artist classifier on this ablation model's full generation set for a fair
    # apples-to-apples recognition-rate comparison against baseline's 18%/27%.
    print("\nTraining classifier + scoring ablation generations for recognition rate...", flush=True)
    X_train_text = train_df["lyrics"].apply(clean_lyrics)
    X_test_text = test_df["lyrics"].apply(clean_lyrics)
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    Xtr = vectorizer.fit_transform(X_train_text)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(Xtr, train_df["artist"])

    all_correct, all_total = 0, 0
    per_artist_recognition = {}
    for artist in ARTISTS:
        gens_full = []
        for record in bleu_rouge["lstm"][artist]["generations"]:
            generated = generate_continuation_only(
                model, tokenizer, artist_tag(artist), record["prompt"], seq_len=SEQ_LEN, max_new_tokens=20
            )
            gens_full.append(generated)
        preds = clf.predict(vectorizer.transform(gens_full))
        correct = sum(1 for p in preds if p == artist)
        per_artist_recognition[artist] = correct / len(preds)
        all_correct += correct
        all_total += len(preds)
        print(f"[ablation] {artist}: recognized as itself {correct}/{len(preds)} ({correct/len(preds):.2%})", flush=True)

    overall_rate = all_correct / all_total
    print(f"[ablation] OVERALL recognition rate: {overall_rate:.2%} (baseline LSTM was 18.00%)", flush=True)

    output = {
        "vocab_size": ABLATION_VOCAB_SIZE,
        "perplexity": ppl,
        "baseline_perplexity": 185.99912680056192,
        "unk_counts": unk_counts,
        "samples": samples,
        "recognition_rate_overall": overall_rate,
        "recognition_rate_per_artist": per_artist_recognition,
        "baseline_recognition_rate_overall": 0.18,
    }
    with open("results/ablation_vocab_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nSaved results/ablation_vocab_results.json", flush=True)


if __name__ == "__main__":
    main()
