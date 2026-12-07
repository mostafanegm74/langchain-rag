"""Text normalisation for mixed Arabic / English search.

Arabic has many spelling variants of the same word (diacritics, alef forms, taa marbuta),
so we map them to one canonical form before indexing *and* before searching.
"""

import re

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_TABLE = str.maketrans(
    {
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",  # alef variants -> bare alef
        "ى": "ي",                                  # alef maksura -> yaa
        "ة": "ه",                                  # taa marbuta -> haa
        **{chr(0x0660 + i): str(i) for i in range(10)},  # Arabic-Indic digits -> 0-9
        **{chr(0x06F0 + i): str(i) for i in range(10)},  # Eastern Arabic-Indic digits -> 0-9
    }
)  # fmt: skip


def normalize(text: str) -> str:
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    return text.translate(_TABLE).lower()


_RAW_STOPWORDS = """
a an the of is are was were be do does did i me my we you your to in on at by for from with and or
what how when where which who whom can could should would will it its this that there any
من في على الى إلى عن هل ما ماذا هي هو كم كيف متى اين أين لا لم ان إن أن او أو هذا هذه ذلك التي الذي كل
""".split()
STOPWORDS = frozenset(_RAW_STOPWORDS) | frozenset(normalize(w) for w in _RAW_STOPWORDS)

_TOKEN = re.compile(r"\w+")


def make_preprocessor(arabic_normalization: bool = True, remove_stopwords: bool = True):
    """Build the text-cleaning function handed to the TF-IDF vectorizers.

    Stopword removal matters for abstention: without it, a question like "What is the capital
    of France?" scores well against any document just because they share "the", "of", "is".
    """
    norm = normalize if arabic_normalization else str.lower

    def prepare(text: str) -> str:
        tokens = _TOKEN.findall(norm(text))
        if remove_stopwords:
            tokens = [t for t in tokens if t not in STOPWORDS]
        return " ".join(tokens)

    return prepare
