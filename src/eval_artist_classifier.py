"""
M3: Auxiliary artist-conditioning classifier.

Per the M1 proposal's Expected Outcomes: "a simple artist classifier trained
on real lyrics, used to score generated samples and verify that generations
conditioned on a given artist tag are predicted as that artist above chance."

Methodology:
1. Train a simple TF-IDF + Logistic Regression classifier on REAL cleaned
   lyrics (5-way artist classification) using the same train split as the
   language models.
2. Sanity-check the classifier's own accuracy on real held-out test lyrics.
3. Apply it to the LSTM/BiLSTM's generated continuations (reused from
   eval_bleu_rouge.py's saved output) and measure: what fraction of
   generations conditioned on artist X are classified as artist X? Compare
   against the chance baseline (20% for 5 balanced classes).
"""
import json
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, "src")
from clean_lyrics import clean_lyrics
from eval_common import load_split_and_tokenizer

ARTISTS = ["Drake", "Kendrick Lamar", "The Weeknd", "Taylor Swift", "Coldplay"]
CHANCE_BASELINE = 1 / len(ARTISTS)


def train_classifier(train_df, test_df):
    X_train_text = train_df["lyrics"].apply(clean_lyrics)
    X_test_text = test_df["lyrics"].apply(clean_lyrics)

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, train_df["artist"])

    y_pred = clf.predict(X_test)
    real_acc = accuracy_score(test_df["artist"], y_pred)
    print(f"Classifier accuracy on REAL held-out lyrics: {real_acc:.4f}  "
          f"(chance = {CHANCE_BASELINE:.2f})", flush=True)
    print(classification_report(test_df["artist"], y_pred), flush=True)

    return vectorizer, clf, real_acc


def score_generations(vectorizer, clf):
    with open("results/bleu_rouge_results.json") as f:
        bleu_rouge = json.load(f)

    results = {}
    for label in ["lstm", "bilstm"]:
        per_artist = {}
        all_correct, all_total = 0, 0

        for artist in ARTISTS:
            gens = [g["generated"] for g in bleu_rouge[label][artist]["generations"]]
            X = vectorizer.transform(gens)
            preds = clf.predict(X)
            correct = sum(1 for p in preds if p == artist)
            total = len(preds)

            per_artist[artist] = {
                "n": total,
                "recognized_as_correct_artist": correct,
                "recognition_rate": correct / total if total else 0.0,
                "predicted_distribution": {a: int((preds == a).sum()) for a in ARTISTS},
            }
            all_correct += correct
            all_total += total
            print(f"[{label}] {artist}: recognized as itself {correct}/{total} "
                  f"({correct/total:.2%})", flush=True)

        overall_rate = all_correct / all_total if all_total else 0.0
        per_artist["overall"] = {"recognition_rate": overall_rate, "n": all_total}
        print(f"[{label}] OVERALL recognition rate: {overall_rate:.2%} "
              f"(chance = {CHANCE_BASELINE:.2%})\n", flush=True)

        results[label] = per_artist

    return results


def main():
    train_df, test_df, _ = load_split_and_tokenizer()

    vectorizer, clf, real_acc = train_classifier(train_df, test_df)
    generation_results = score_generations(vectorizer, clf)

    output = {
        "classifier_real_lyrics_accuracy": real_acc,
        "chance_baseline": CHANCE_BASELINE,
        "generation_recognition": generation_results,
    }
    with open("results/artist_classifier_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("Saved results/artist_classifier_results.json", flush=True)


if __name__ == "__main__":
    main()
