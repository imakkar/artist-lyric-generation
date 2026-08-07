"""
Interactive demo: pick an artist and a prompt, get a generated continuation.
This is the actual demo the M1 proposal promised for the final video --
"pick artist -> type prompt -> generated verse" -- pulled out of the eval
pipeline into something runnable on its own.

Usage:
    python src/generate_demo.py --artist drake --prompt "started from the bottom"
    python src/generate_demo.py --artist "taylor swift" --prompt "long story short" --model bilstm --words 40

Or run with no args for an interactive prompt loop.
"""
import argparse
import sys

from clean_lyrics import artist_tag
from eval_common import load_split_and_tokenizer, load_model, generate_continuation_only

ARTISTS = ["drake", "kendrick lamar", "the weeknd", "taylor swift", "coldplay"]


def run(artist: str, prompt: str, model_label: str, num_words: int, model, tokenizer):
    tag = artist_tag(artist)
    continuation = generate_continuation_only(
        model, tokenizer, tag, prompt, max_new_tokens=num_words
    )
    print(f"\n[{model_label.upper()} | {artist}]")
    print(f"  prompt:  {prompt}")
    print(f"  verse:   {prompt} {continuation}\n")


def main():
    parser = argparse.ArgumentParser(description="Generate an artist-conditioned lyric continuation.")
    parser.add_argument("--artist", choices=ARTISTS, help=f"One of: {', '.join(ARTISTS)}")
    parser.add_argument("--prompt", help="Seed text to continue from")
    parser.add_argument("--model", choices=["lstm", "bilstm"], default="lstm")
    parser.add_argument("--words", type=int, default=20, help="Number of words to generate")
    args = parser.parse_args()

    print("Loading tokenizer and model (this reproduces the exact M2 training split)...")
    _, _, tokenizer = load_split_and_tokenizer()
    model = load_model(args.model)

    if args.artist and args.prompt:
        run(args.artist, args.prompt, args.model, args.words, model, tokenizer)
        return

    print("\nInteractive mode. Artists:", ", ".join(ARTISTS))
    print("Type 'quit' to exit.\n")
    while True:
        artist = input("Artist: ").strip().lower()
        if artist in ("quit", "exit"):
            sys.exit(0)
        if artist not in ARTISTS:
            print(f"  Unknown artist. Choose one of: {', '.join(ARTISTS)}")
            continue
        prompt = input("Prompt: ").strip()
        if not prompt:
            print("  Prompt can't be empty.")
            continue
        run(artist, prompt, args.model, args.words, model, tokenizer)


if __name__ == "__main__":
    main()
