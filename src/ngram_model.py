"""
Artist-conditioned n-gram language model baseline (M2, per M1 proposal
Methodology: "an n-gram language model baseline (NLTK)").

One model is trained per artist so the "conditioning" is just which
sub-model gets sampled from -- the simplest possible baseline against
which the LSTM/BiLSTM and (M3) Transformer are compared.
"""
from collections import defaultdict, Counter
import math
import random

from nltk.util import ngrams
from nltk.tokenize import word_tokenize


class ArtistNgramModel:
    def __init__(self, n: int = 3):
        self.n = n
        self.models = {}  # artist -> {context: Counter(next_word)}
        self.vocab = {}   # artist -> set(words)

    def fit(self, artist: str, texts: list[str]):
        """Train an n-gram model for one artist on a list of cleaned lyric strings."""
        context_counts = defaultdict(Counter)
        vocab = set()

        for text in texts:
            tokens = word_tokenize(text)
            vocab.update(tokens)
            padded = ["<s>"] * (self.n - 1) + tokens + ["</s>"]
            for gram in ngrams(padded, self.n):
                context, next_word = gram[:-1], gram[-1]
                context_counts[context][next_word] += 1

        self.models[artist] = context_counts
        self.vocab[artist] = vocab

    def _prob(self, artist: str, context: tuple, word: str) -> float:
        """Laplace (add-1) smoothed probability of `word` given `context`."""
        counts = self.models[artist][context]
        vocab_size = len(self.vocab[artist]) + 1  # +1 for </s> / unseen
        total = sum(counts.values())
        return (counts.get(word, 0) + 1) / (total + vocab_size)

    def perplexity(self, artist: str, texts: list[str]) -> float:
        """Perplexity of held-out `texts` under the artist's trained n-gram model."""
        log_prob_sum = 0.0
        n_words = 0
        for text in texts:
            tokens = word_tokenize(text)
            padded = ["<s>"] * (self.n - 1) + tokens + ["</s>"]
            for gram in ngrams(padded, self.n):
                context, word = gram[:-1], gram[-1]
                p = self._prob(artist, context, word)
                log_prob_sum += math.log(p)
                n_words += 1
        return math.exp(-log_prob_sum / n_words) if n_words else float("inf")

    def generate(self, artist: str, prompt: str, max_len: int = 30) -> str:
        """Generate a continuation for `prompt` conditioned on `artist`."""
        tokens = word_tokenize(prompt)
        context = tuple((["<s>"] * (self.n - 1) + tokens)[-(self.n - 1):])
        output = list(tokens)

        for _ in range(max_len):
            counts = self.models[artist][context]
            if not counts:
                break
            words, weights = zip(*counts.items())
            next_word = random.choices(words, weights=weights, k=1)[0]
            if next_word == "</s>":
                break
            output.append(next_word)
            context = tuple((list(context) + [next_word])[-(self.n - 1):])

        return " ".join(output)
