"""
Streams the Genius Song Lyrics dataset (HF mirror of the Kaggle dataset cited
in the M1 proposal) and counts English-language songs per candidate artist,
without downloading the full ~12GB file.
"""
from datasets import load_dataset

CANDIDATES = [
    "Drake", "Kendrick Lamar", "Eminem", "Kanye West",
    "Taylor Swift", "Ed Sheeran", "Adele",
    "The Weeknd", "Beyonce", "Rihanna",
    "Arctic Monkeys", "Coldplay",
    "Morgan Wallen", "Luke Combs",
]

def main():
    ds = load_dataset(
        "sebastiandizon/genius-song-lyrics",
        data_files="song_lyrics 2.csv",
        split="train",
        streaming=True,
    )

    counts = {name: 0 for name in CANDIDATES}
    tag_seen = {name: set() for name in CANDIDATES}
    lang_ok = {name: 0 for name in CANDIDATES}

    target_lower = {name.lower(): name for name in CANDIDATES}

    n_scanned = 0
    for row in ds:
        n_scanned += 1
        artist = (row.get("artist") or "").strip()
        key = artist.lower()
        if key in target_lower:
            name = target_lower[key]
            counts[name] += 1
            tag_seen[name].add(row.get("tag"))
            if row.get("language") == "en":
                lang_ok[name] += 1

        if n_scanned % 500_000 == 0:
            print(f"...scanned {n_scanned:,} rows")

        # Full dataset is ~5.3M rows. This reconnaissance pass caps at 2M
        # rows (random order, so still representative for ranking purposes)
        # to get fast results. The real filtering pass in the pipeline script
        # scans the full file once to pull exact matching rows.
        if n_scanned >= 2_000_000:
            break

    print("\nArtist               | total rows | English rows | genre tags")
    print("-" * 70)
    for name in CANDIDATES:
        print(f"{name:<20} | {counts[name]:>10} | {lang_ok[name]:>12} | {tag_seen[name]}")

if __name__ == "__main__":
    main()
