"""
Streams the full Genius Song Lyrics CSV (HF mirror of the Kaggle dataset
cited in the M1 proposal) directly over HTTP and filters down to just the
5 chosen artists, without ever writing the full ~9GB file to disk.

Artist roster locked in M2 planning (see Project/MEMORY.md), backed by a
representative sample of the real dataset:
  Drake, Kendrick Lamar, The Weeknd, Taylor Swift, Coldplay
"""
import sys
import requests
import pandas as pd

URL = "https://huggingface.co/datasets/sebastiandizon/genius-song-lyrics/resolve/main/song_lyrics%202.csv"
COLUMNS = ["title", "tag", "artist", "year", "views", "features", "lyrics",
           "id", "language_cld3", "language_ft", "language"]

ARTISTS = ["Drake", "Kendrick Lamar", "The Weeknd", "Taylor Swift", "Coldplay"]
MAX_PER_ARTIST = 250  # cap per proposal's ~150-250 songs/artist target


def main():
    resp = requests.get(URL, stream=True)
    resp.raise_for_status()

    reader = pd.read_csv(resp.raw, chunksize=100_000, on_bad_lines="skip",
                          engine="python")

    kept = {name: [] for name in ARTISTS}
    n_scanned = 0

    for chunk in reader:
        n_scanned += len(chunk)
        sub = chunk[chunk["artist"].isin(ARTISTS) & (chunk["language"] == "en")]
        for name, grp in sub.groupby("artist"):
            if len(kept[name]) < MAX_PER_ARTIST:
                kept[name].append(grp)

        counts = {name: sum(len(g) for g in frames) for name, frames in kept.items()}
        print(f"scanned {n_scanned:,} rows | " +
              ", ".join(f"{n}={c}" for n, c in counts.items()), file=sys.stderr)

        if all(counts[name] >= MAX_PER_ARTIST for name in ARTISTS):
            print("All artists reached target count, stopping early.", file=sys.stderr)
            break

    frames = []
    for name, chunks in kept.items():
        if chunks:
            df = pd.concat(chunks, ignore_index=True).head(MAX_PER_ARTIST)
            frames.append(df)

    final = pd.concat(frames, ignore_index=True)
    final = final[["artist", "tag", "title", "year", "views", "lyrics", "language"]]
    final.to_csv("data/raw_artist_subset.csv", index=False)

    print("\nFinal subset counts:")
    print(final.groupby("artist").size())
    print(f"\nTotal songs: {len(final)}")


if __name__ == "__main__":
    main()
