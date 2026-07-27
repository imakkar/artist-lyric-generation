"""
Shared loading logic for M3 evaluation scripts.

IMPORTANT: The tokenizer used to train the M2 models was never persisted to
disk -- it was rebuilt fresh inside train_lstm.py's run() function each time.
To evaluate the saved model weights correctly, this module reproduces the
EXACT same train/test split (fixed random_state=42, same source CSV) and
rebuilds the tokenizer identically, so word-to-index mappings match what the
saved models were actually trained on. This is fragile by construction (any
change to data/raw_artist_subset.csv or clean_lyrics.py would silently break
it) -- flagged here rather than hidden, and fixed properly for any future
retraining by having train_lstm.py save the tokenizer going forward.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

from clean_lyrics import prepare_sequence, clean_lyrics, artist_tag
from lstm_model import build_tokenizer

SEQ_LEN = 20


def load_split_and_tokenizer():
    """Reproduces the exact train/test split and tokenizer used in M2 training."""
    df = pd.read_csv("data/raw_artist_subset.csv")
    df["sequence"] = df.apply(lambda r: prepare_sequence(r["artist"], r["lyrics"]), axis=1)
    df = df[df["sequence"].str.split().str.len() > SEQ_LEN]

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    tokenizer = build_tokenizer(train_df["sequence"].tolist())

    return train_df, test_df, tokenizer


def load_model(label: str):
    """label: 'lstm' or 'bilstm'"""
    return tf.keras.models.load_model(f"results/{label}_model.keras")


def generate_continuation_only(model, tokenizer, artist_tag_str: str, prompt: str,
                                seq_len: int = SEQ_LEN, max_new_tokens: int = 20) -> str:
    """
    Same generation mechanism as lstm_model.generate(), but returns ONLY the
    newly generated words -- not the prompt/tag -- so it can be fairly
    compared against a reference continuation for BLEU/ROUGE (M3).
    """
    id_to_word = {v: k for k, v in tokenizer.word_index.items()}
    seed = f"{artist_tag_str} {prompt}"
    token_ids = tokenizer.texts_to_sequences([seed])[0]
    n_seed_tokens = len(token_ids)

    for _ in range(max_new_tokens):
        window = token_ids[-seq_len:]
        window = pad_sequences([window], maxlen=seq_len)
        next_id = int(np.argmax(model.predict(window, verbose=0)[0]))
        token_ids.append(next_id)

    generated_ids = token_ids[n_seed_tokens:]
    words = [id_to_word.get(i, "<UNK>") for i in generated_ids]
    return " ".join(words)
