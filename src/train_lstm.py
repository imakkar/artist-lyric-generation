"""
Trains and evaluates the artist-conditioned LSTM and BiLSTM models (M2).
Run after src/build_dataset.py has produced data/raw_artist_subset.csv.

Unlike the n-gram baseline (one model per artist), this trains ONE shared
model across all artists, conditioned via the prepended artist tag -- this
is the actual controllable-generation mechanism central to the project.
"""
import json
import pandas as pd
from sklearn.model_selection import train_test_split

from clean_lyrics import prepare_sequence, artist_tag
from lstm_model import build_tokenizer, make_sequences, build_lstm_model, perplexity, generate


SEQ_LEN = 20
EPOCHS = 5
BATCH_SIZE = 64


def run(bidirectional: bool, label: str):
    df = pd.read_csv("data/raw_artist_subset.csv")
    df["sequence"] = df.apply(lambda r: prepare_sequence(r["artist"], r["lyrics"]), axis=1)
    df = df[df["sequence"].str.split().str.len() > SEQ_LEN]

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    tokenizer = build_tokenizer(train_df["sequence"].tolist())
    vocab_size = min(len(tokenizer.word_index) + 1, tokenizer.num_words or len(tokenizer.word_index) + 1)

    X_train, y_train = make_sequences(train_df["sequence"].tolist(), tokenizer, SEQ_LEN)
    X_test, y_test = make_sequences(test_df["sequence"].tolist(), tokenizer, SEQ_LEN)

    model = build_lstm_model(vocab_size, SEQ_LEN, bidirectional=bidirectional)
    model.fit(X_train, y_train, validation_data=(X_test, y_test),
              epochs=EPOCHS, batch_size=BATCH_SIZE)

    ppl = perplexity(model, X_test, y_test)
    print(f"\n[{label}] Test perplexity: {ppl:.2f}")

    samples = {}
    for artist in df["artist"].unique():
        tag = artist_tag(artist)
        samples[artist] = generate(model, tokenizer, tag, "i remember when", seq_len=SEQ_LEN)
        print(f"[{label}] {artist}: {samples[artist]}")

    with open(f"results/{label}_results.json", "w") as f:
        json.dump({"perplexity": ppl, "samples": samples}, f, indent=2)

    model.save(f"results/{label}_model.keras")
    return ppl


if __name__ == "__main__":
    print("=== Training LSTM ===")
    run(bidirectional=False, label="lstm")

    print("\n=== Training BiLSTM ===")
    run(bidirectional=True, label="bilstm")
