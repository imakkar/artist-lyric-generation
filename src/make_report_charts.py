"""
Generates the comparison charts used in the Milestone 4 final report.
Reads directly from the saved M2/M3 result JSONs -- no hardcoded numbers.
"""
import json
import numpy as np
import matplotlib.pyplot as plt

ARTISTS = ["Drake", "Kendrick Lamar", "The Weeknd", "Taylor Swift", "Coldplay"]
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

# ---------- Load data ----------
ngram = json.load(open("results/ngram_results.json"))
lstm = json.load(open("results/lstm_results.json"))
bilstm = json.load(open("results/bilstm_results.json"))
bleu_rouge = json.load(open("results/bleu_rouge_results.json"))
classifier = json.load(open("results/artist_classifier_results.json"))
ablation = json.load(open("results/ablation_vocab_results.json"))

# ================= Figure 1: Perplexity comparison (log scale) =================
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(ARTISTS))
width = 0.25

ngram_vals = [ngram[a]["perplexity"] for a in ARTISTS]
lstm_vals = [lstm["perplexity"]] * len(ARTISTS)
bilstm_vals = [bilstm["perplexity"]] * len(ARTISTS)

ax.bar(x - width, ngram_vals, width, label="N-gram (per-artist)", color="#c0504d")
ax.bar(x, lstm_vals, width, label="LSTM (shared model)", color="#4472c4")
ax.bar(x + width, bilstm_vals, width, label="BiLSTM (shared model)", color="#70ad47")

ax.set_yscale("log")
ax.set_ylabel("Perplexity (log scale)")
ax.set_title("Perplexity by Model and Artist")
ax.set_xticks(x)
ax.set_xticklabels(ARTISTS, rotation=20, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("results/fig1_perplexity.png", bbox_inches="tight")
plt.close()

# ================= Figure 2: BLEU + ROUGE comparison =================
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

lstm_rouge = [bleu_rouge["lstm"][a]["rouge1_f"] for a in ARTISTS]
bilstm_rouge = [bleu_rouge["bilstm"][a]["rouge1_f"] for a in ARTISTS]

x = np.arange(len(ARTISTS))
width = 0.35
axes[0].bar(x - width/2, lstm_rouge, width, label="LSTM", color="#4472c4")
axes[0].bar(x + width/2, bilstm_rouge, width, label="BiLSTM", color="#70ad47")
axes[0].set_ylabel("ROUGE-1 F-measure")
axes[0].set_title("ROUGE-1 by Artist")
axes[0].set_xticks(x)
axes[0].set_xticklabels(ARTISTS, rotation=25, ha="right")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

models = ["LSTM", "BiLSTM"]
overall_bleu = [bleu_rouge["lstm"]["overall"]["bleu"], bleu_rouge["bilstm"]["overall"]["bleu"]]
axes[1].bar(models, overall_bleu, color=["#4472c4", "#70ad47"])
axes[1].set_ylabel("Corpus-level BLEU")
axes[1].set_title("Overall BLEU: LSTM vs. BiLSTM")
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("results/fig2_bleu_rouge.png", bbox_inches="tight")
plt.close()

# ================= Figure 3: Artist recognition rate (incl. ablation) =================
fig, ax = plt.subplots(figsize=(8.5, 5))
x = np.arange(len(ARTISTS))
width = 0.25

lstm_rec = [classifier["generation_recognition"]["lstm"][a]["recognition_rate"] for a in ARTISTS]
bilstm_rec = [classifier["generation_recognition"]["bilstm"][a]["recognition_rate"] for a in ARTISTS]
ablation_rec = [ablation["recognition_rate_per_artist"][a] for a in ARTISTS]

ax.bar(x - width, lstm_rec, width, label="LSTM (vocab=8,000)", color="#4472c4")
ax.bar(x, bilstm_rec, width, label="BiLSTM (vocab=8,000)", color="#70ad47")
ax.bar(x + width, ablation_rec, width, label="LSTM (vocab=16,200, ablation)", color="#ed7d31")

ax.axhline(y=0.20, color="black", linestyle="--", linewidth=1, label="Chance level (20%)")

ax.set_ylabel("Recognized as conditioned artist")
ax.set_title("Artist-Conditioning Recognition Rate by Model")
ax.set_xticks(x)
ax.set_xticklabels(ARTISTS, rotation=20, ha="right")
ax.set_ylim(0, 0.6)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("results/fig3_recognition_rate.png", bbox_inches="tight")
plt.close()

print("Saved: results/fig1_perplexity.png, results/fig2_bleu_rouge.png, results/fig3_recognition_rate.png")
