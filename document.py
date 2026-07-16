"""Load the file, tag it with page numbers, and retrieve relevant chunks.

Dataset has no real pages, but the filing text keeps its printed page
footers ("AIG | 2019 Form 10-K 75" / "75 AIG | 2019 Form 10-K"). We use those to
attach a page number to every chunk, and later to prove an extracted quote came
from the document.
"""
import json
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config

SECTIONS = [f"section_{s}" for s in
            ["1", "1A", "1B", "2", "3", "4", "5", "6", "7", "7A", "8",
             "9", "9A", "9B", "10", "11", "12", "13", "14", "15"]]

# page footer/header markers, number on either side of the branded string
_PAGE = re.compile(r"(?:(\d{1,3})\s+)?AIG \| 2019 Form 10-K(?:\s+(\d{1,3}))?")


def load_document():
    """Return the filing text as one whitespace-normalised string."""
    doc = _load_raw()
    text = " ".join((doc.get(s) or "").strip() for s in SECTIONS)
    return re.sub(r"\s+", " ", text).strip()


def _load_raw():
    if os.path.exists(config.RAW_CACHE):
        return json.load(open(config.RAW_CACHE))
    from datasets import load_dataset
    for year in config.YEARS:
        for split in ("train", "validation", "test"):
            try:
                ds = load_dataset(config.DATASET, f"year_{year}", split=split,
                                  streaming=True, trust_remote_code=True)
            except Exception:
                continue
            for r in ds:
                if str(r.get("cik", "")).strip() == str(config.CIK):
                    os.makedirs(os.path.dirname(config.RAW_CACHE), exist_ok=True)
                    json.dump(r, open(config.RAW_CACHE, "w"))
                    return r
    raise RuntimeError(f"AIG (cik {config.CIK}) not found in {config.YEARS}")


def page_markers(text):
    """List of (char_offset, page_number) for every page marker, sane range only."""
    out = []
    for m in _PAGE.finditer(text):
        n = m.group(1) or m.group(2)
        if n and 1 <= int(n) <= 400:
            out.append((m.start(), int(n)))
    return out


def page_at(offset, markers):
    """Page number of the marker nearest a character offset."""
    if not markers:
        return None
    return min(markers, key=lambda m: abs(m[0] - offset))[1]


def make_chunks(text, markers, size=220, overlap=40):
    """Split into ~page-sized word windows, each tagged with its page number."""
    words = text.split()
    # offset of each word so we can look up its page
    offs, pos = [], 0
    for w in words:
        offs.append(text.index(w, pos)); pos = offs[-1] + len(w)
    chunks, step = [], size - overlap
    for i in range(0, len(words), step):
        w = words[i:i + size]
        if not w:
            break
        chunks.append({"text": " ".join(w), "page": page_at(offs[i], markers)})
        if i + size >= len(words):
            break
    return chunks


def retrieve(chunks, query, k=config.TOP_K):
    """Top-k chunks for a query by TF-IDF cosine similarity."""
    texts = [c["text"] for c in chunks]
    vec = TfidfVectorizer(stop_words="english").fit(texts + [query])
    sims = cosine_similarity(vec.transform([query]), vec.transform(texts))[0]
    order = sims.argsort()[::-1][:k]
    return [chunks[i] for i in order]
