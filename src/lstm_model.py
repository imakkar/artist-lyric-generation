"""
Artist-conditioned LSTM/BiLSTM language model (M2, per M1 proposal
Methodology: "an LSTM and a BiLSTM in TensorFlow/Keras").

Unlike the per-artist n-gram baseline, this is a SINGLE shared model that
learns to condition on the artist tag prepended to each sequence -- this is
the actual "controllable generation" mechanism the whole project is built
around.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense


def build_tokenizer(texts: list[str], vocab_size: int = 8000) -> Tokenizer:
    tok = Tokenizer(num_words=vocab_size, oov_token="<UNK>")
    tok.fit_on_texts(texts)
    return tok


def make_sequences(texts: list[str], tokenizer: Tokenizer, seq_len: int = 20):
    """Turn artist-tagged lyric strings into fixed-length (X, y) next-word pairs."""
    X, y = [], []
    for text in texts:
        token_ids = tokenizer.texts_to_sequences([text])[0]
        for i in range(seq_len, len(token_ids)):
            X.append(token_ids[i - seq_len:i])
            y.append(token_ids[i])
    return np.array(X), np.array(y)


def build_lstm_model(vocab_size: int, seq_len: int, bidirectional: bool = False):
    model = Sequential()
    model.add(Embedding(input_dim=vocab_size, output_dim=128, input_length=seq_len))
    if bidirectional:
        model.add(Bidirectional(LSTM(128)))
    else:
        model.add(LSTM(128))
    model.add(Dense(vocab_size, activation="softmax"))
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def perplexity(model, X, y) -> float:
    preds = model.predict(X, verbose=0)
    log_prob_sum = 0.0
    for i in range(len(y)):
        p = preds[i, y[i]]
        log_prob_sum += np.log(p + 1e-12)
    return float(np.exp(-log_prob_sum / len(y)))


def generate(model, tokenizer, artist_tag: str, prompt: str, seq_len: int = 20,
             max_new_tokens: int = 30) -> str:
    id_to_word = {v: k for k, v in tokenizer.word_index.items()}
    seed = f"{artist_tag} {prompt}"
    token_ids = tokenizer.texts_to_sequences([seed])[0]

    for _ in range(max_new_tokens):
        window = token_ids[-seq_len:]
        window = pad_sequences([window], maxlen=seq_len)
        next_id = int(np.argmax(model.predict(window, verbose=0)[0]))
        token_ids.append(next_id)

    words = [id_to_word.get(i, "<UNK>") for i in token_ids]
    return " ".join(words)
