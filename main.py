"""Run the file extraction end to end.
For every variable: retrieve the relevant chunks, ask LLM for 5 values with a
page number and a source quote, verify each quote against the document, and score
the value against ground truth. Writes results/aig_extractions.csv.
"""
import os
import re

import pandas as pd

import config
import document as D
from extract import extract_variable, make_client


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def clean_norm(s):                       # for fuzzy comparison
    return re.sub(r"[^a-z0-9 ]", " ", norm(s).lower()).strip()


def to_number(s):
    s = str(s).strip().lower().replace(",", "")
    neg = s.startswith("(") and s.endswith(")")
    s = re.sub(r"[^0-9.\-]", "", s)
    try:
        v = float(s)
    except ValueError:
        return None
    return -abs(v) if neg else v


def value_matches(vtype, extracted, truth):
    if vtype == "numeric":
        a, b = to_number(extracted), to_number(truth)
        if a is None or b is None:
            return False
        return abs(a - b) <= config.NUMERIC_TOLERANCE * abs(b)
    e, t = clean_norm(extracted), clean_norm(truth)
    return bool(e) and (e == t or e in t or t in e)


def verify_quote(src, full, full_lower, markers):
    """Checking if the quote in the document? If so, return the page from its location."""
    s = norm(src)
    idx = full_lower.find(s.lower())
    if idx >= 0:
        # only trust the derived page for a specific (long-enough) quote; for a
        # short quote fall back to the [page N] tag the model reported
        return True, (D.page_at(idx, markers) if len(s) >= 15 else None)
    alnum = re.sub(r"[^a-z0-9]", "", s.lower())
    found = len(alnum) >= 8 and alnum in re.sub(r"[^a-z0-9]", "", full_lower)
    return found, None


def pick(obs, key, used):
    """Match an extracted object to a ground-truth label; fall back to order."""
    kn = clean_norm(key)
    for i, o in enumerate(obs):
        if i in used:
            continue
        ln = clean_norm(o.get("label", ""))
        if ln == kn or kn in ln or ln in kn:
            used.add(i)
            return o
    for i, o in enumerate(obs):
        if i not in used:
            used.add(i)
            return o
    return None


def main():
    text = D.load_document()
    markers = D.page_markers(text)
    chunks = D.make_chunks(text, markers)
    full_lower = text.lower()
    client = make_client()

    rows = []
    for var in config.VARIABLES:
        top = D.retrieve(chunks, var["query"])
        obs = extract_variable(client, var, top)
        gt = config.GROUND_TRUTH[var["name"]]
        used = set()
        for label, truth in gt.items():
            o = pick(obs, label, used) or {}
            src = str(o.get("source_text", "")).strip()
            found, qpage = verify_quote(src, text, full_lower, markers)
            rows.append({
                "variable": var["name"], "type": var["type"], "observation": label,
                "ground_truth": truth, "extracted": o.get("value", ""),
                "value_match": value_matches(var["type"], o.get("value", ""), truth),
                "page": qpage if qpage is not None else o.get("page", ""),
                "text_found_in_document": found,
                "source_text": src,
            })

    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/aig_extractions.csv", index=False)

    acc = df.value_match.mean()
    ver = df.text_found_in_document.mean()
    print(f"\nExtracted {len(df)} values across {len(config.VARIABLES)} variables")
    print(f"  value accuracy         : {acc:.1%} ({df.value_match.sum()}/{len(df)})")
    print(f"  source text verified   : {ver:.1%} ({df.text_found_in_document.sum()}/{len(df)})")
    print("  wrote results/aig_extractions.csv")


if __name__ == "__main__":
    main()
