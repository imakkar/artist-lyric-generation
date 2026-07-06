"""
Trains and evaluates the artist-conditioned n-gram baseline (M2).
Run after src/build_dataset.py has produced data/raw_artist_subset.csv.
"""
import json
import pandas as pd
from sklearn.model_selection import train_test_split

from clean_lyrics import clean_lyrics
from ngram_model import ArtistNgramModel


def main():
    df = pd.read_csv("data/raw_artist_subset.csv")
    df["cleaned"] = df["lyrics"].apply(clean_lyrics)
    df = df[df["cleaned"].str.len() > 0]

    model = ArtistNgramModel(n=3)
    results = {}

    for artist, grp in df.groupby("artist"):
        train_texts, test_texts = train_test_split(
            grp["cleaned"].tolist(), test_size=0.2, random_state=42
        )
        model.fit(artist, train_texts)
        ppl = model.perplexity(artist, test_texts)
        sample = model.generate(artist, "i remember when", max_len=20)

        results[artist] = {"perplexity": ppl, "sample_generation": sample}
        print(f"{artist:<20} perplexity={ppl:.2f}")
        print(f"  sample: {sample}\n")

    with open("results/ngram_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Saved results/ngram_results.json")


if __name__ == "__main__":
    main()
