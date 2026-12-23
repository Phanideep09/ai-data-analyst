"""
spacy.py — a tiny stand-in for spaCy, for machines where spaCy cannot be loaded.

WHY THIS EXISTS: on locked-down Windows PCs an "Application Control" / Device Guard policy
blocks spaCy's compiled extensions ("DLL load failed while importing numpy_ops: An Application
Control policy has blocked this file").  The AI Data Analyst only uses spaCy for two small
things — noun phrases and noun lemmas — and this file provides both in plain Python.

HOW TO USE: put this file in the SAME FOLDER as app.py.  Python finds it before the real
spaCy package, so `import spacy` / `spacy.load("en_core_web_sm")` use this instead.
No other file needs to change.  Delete this file to go back to real spaCy.

It implements only what the app calls:  load(name) -> nlp(text) -> doc
    doc.noun_chunks   -> objects with .text        (runs of consecutive content words)
    iter(doc)         -> tokens with .lemma_, .pos_  ("NOUN" for content words)
"""

import re

_STOP = set("""
a an the of in on at for to from by with without and or but not no is are was were be been being am do does
did has have had having will would can could should what which who whom whose how many much show list give
find get tell display me my our their its it this that these those there than then also all any each every
per only just about as if so some such very more most less least above below over under between after
before since until top bottom best worst highest lowest largest smallest biggest maximum minimum average mean
avg total sum count number greater equal exceeding exceeds older younger bigger higher lower longer shorter
heavier lighter cheaper fewer please
""".split())

_PLURAL_ONLY = {"sales", "news", "series", "species", "statistics", "economics", "logistics", "physics",
                "mathematics", "analytics", "headquarters", "means", "always", "perhaps", "yes"}


def _lemma(word: str) -> str:
    """Tiny singulariser: employees->employee, salaries->salary, statuses->status; sales stays sales."""
    w = word.lower()
    if w in _PLURAL_ONLY:
        return w
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("sses", "uses", "ises")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


class _Token:
    __slots__ = ("text", "lemma_", "pos_")

    def __init__(self, text):
        self.text = text
        self.lemma_ = _lemma(text)
        content = text.lower() not in _STOP and not text[0].isdigit()
        self.pos_ = "NOUN" if content else "OTHER"


class _Chunk:
    __slots__ = ("text",)

    def __init__(self, text):
        self.text = text


class _Doc:
    def __init__(self, text):
        self._tokens = [_Token(w) for w in re.findall(r"[a-zA-Z_][a-zA-Z0-9_']*|\d+(?:\.\d+)?", text)]

    def __iter__(self):
        return iter(self._tokens)

    @property
    def noun_chunks(self):
        chunks, run = [], []
        for tok in self._tokens:
            if tok.pos_ == "NOUN":
                run.append(tok.text)
            elif run:
                chunks.append(_Chunk(" ".join(run)))
                run = []
        if run:
            chunks.append(_Chunk(" ".join(run)))
        return chunks


def load(name=None, **kwargs):
    """Mimics spacy.load(): returns a callable that turns text into a doc."""
    return lambda text: _Doc(text)
