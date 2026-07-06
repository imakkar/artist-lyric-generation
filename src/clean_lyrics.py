"""
Lyric cleaning utilities shared by all model stages (n-gram, LSTM/BiLSTM,
and later the Transformer in M3).

Per the M1 proposal's Methodology section: lowercasing, punctuation
normalization, removal of structural tags (e.g. "[Chorus]"), and insertion
of an artist-conditioning token at the start of each sequence.
"""
import re
import string

STRUCTURE_TAG_RE = re.compile(r"\[[^\]]*\]")  # strips [Chorus], [Verse 1], etc.
WHITESPACE_RE = re.compile(r"\s+")


def artist_tag(artist: str) -> str:
    """Build the conditioning token for an artist, e.g. 'Drake' -> '<artist=drake>'."""
    slug = artist.lower().strip().replace(" ", "_")
    return f"<artist={slug}>"


def clean_lyrics(text: str) -> str:
    """Lowercase, strip structural tags and punctuation, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = STRUCTURE_TAG_RE.sub(" ", text)
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def prepare_sequence(artist: str, lyrics: str) -> str:
    """Clean lyrics and prepend the artist-conditioning token."""
    return f"{artist_tag(artist)} {clean_lyrics(lyrics)}"
