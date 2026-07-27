"""
M3: BLEU and ROUGE evaluation.

Methodology (matches what the M1 proposal committed to): for each held-out
test-set song, take the first PROMPT_LEN words as a prompt, generate the
next GEN_LEN words with the model (conditioned on the correct artist tag),
and compare that generated continuation against the REAL next GEN_LEN words
the artist actually wrote, using corpus-level BLEU and ROUGE-1/ROUGE-L.

Reported both per-artist and overall, for both the LSTM and BiLSTM models.
"""
import json
import sys

import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer

sys.path.insert(0, "src")
from clean_lyrics import clean_lyrics, artist_tag
from eval_common import load_split_and_tokenizer, load_model, generate_continuation_only, SEQ_LEN

PROMPT_LEN = 10
GEN_LEN = 20
MAX_SONGS_PER_ARTIST = 20  # cap for runtime; test set has 250 songs total across 5 artists


def build_eval_pairs(test_df):
    """For each artist, build (prompt, reference_continuation) pairs from held-out songs."""
    pairs_by_artist = {}
    for artist, group in test_df.groupby("artist"):
        pairs = []
        for _, row in group.head(MAX_SONGS_PER_ARTIST).iterrows():
            words = clean_lyrics(row["lyrics"]).split()
            if len(words) < PROMPT_LEN + GEN_LEN:
                continue
            prompt = " ".join(words[:PROMPT_LEN])
            reference = words[PROMPT_LEN:PROMPT_LEN + GEN_LEN]
            pairs.append((prompt, reference))
        pairs_by_artist[artist] = pairs
    return pairs_by_artist


def evaluate_model(label, tokenizer, pairs_by_artist):
    model = load_model(label)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    smoothing = SmoothingFunction().method1

    results = {}
    all_refs, all_hyps = [], []

    for artist, pairs in pairs_by_artist.items():
        tag = artist_tag(artist)
        refs, hyps = [], []
        prompts_used = []

        for prompt, reference in pairs:
            generated = generate_continuation_only(
                model, tokenizer, tag, prompt, seq_len=SEQ_LEN, max_new_tokens=GEN_LEN
            )
            hyp_words = generated.split()
            refs.append(reference)
            hyps.append(hyp_words)
            prompts_used.append(prompt)

        bleu = corpus_bleu([[r] for r in refs], hyps, smoothing_function=smoothing)
        rouge1_scores = [scorer.score(" ".join(r), " ".join(h))["rouge1"].fmeasure
                          for r, h in zip(refs, hyps)]
        rougeL_scores = [scorer.score(" ".join(r), " ".join(h))["rougeL"].fmeasure
                          for r, h in zip(refs, hyps)]

        results[artist] = {
            "n_songs": len(pairs),
            "bleu": bleu,
            "rouge1_f": sum(rouge1_scores) / len(rouge1_scores) if rouge1_scores else 0.0,
            "rougeL_f": sum(rougeL_scores) / len(rougeL_scores) if rougeL_scores else 0.0,
            # Saved for reuse by the artist classifier (M3) and error analysis (M3) --
            # avoids regenerating the same 100 songs x 20 tokens twice.
            "generations": [
                {"prompt": p, "reference": " ".join(r), "generated": " ".join(h)}
                for p, r, h in zip(prompts_used, refs, hyps)
            ],
        }
        all_refs.extend([[r] for r in refs])
        all_hyps.extend(hyps)
        print(f"[{label}] {artist}: BLEU={bleu:.4f}  ROUGE-1={results[artist]['rouge1_f']:.4f}  "
              f"ROUGE-L={results[artist]['rougeL_f']:.4f}  (n={len(pairs)})", flush=True)

    overall_bleu = corpus_bleu(all_refs, all_hyps, smoothing_function=smoothing)
    results["overall"] = {"bleu": overall_bleu, "n_songs": len(all_hyps)}
    print(f"[{label}] OVERALL BLEU: {overall_bleu:.4f}  (n={len(all_hyps)})", flush=True)

    return results


def main():
    nltk.download("punkt", quiet=True)
    train_df, test_df, tokenizer = load_split_and_tokenizer()
    pairs_by_artist = build_eval_pairs(test_df)

    print("Test pairs per artist:", {a: len(p) for a, p in pairs_by_artist.items()}, flush=True)

    all_results = {}
    for label in ["lstm", "bilstm"]:
        print(f"\n=== Evaluating {label.upper()} ===", flush=True)
        all_results[label] = evaluate_model(label, tokenizer, pairs_by_artist)

    with open("results/bleu_rouge_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved results/bleu_rouge_results.json", flush=True)


if __name__ == "__main__":
    main()
