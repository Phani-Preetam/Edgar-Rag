"""Asking LLM to extract a variable's five values from the retrieved chunks.

Each value comes back with the page it sits on and a verbatim source quote, so
we can later show the value really came from the document.
"""
import json
import os
import re

import anthropic

import config

SYSTEM = (
    "You extract facts from SEC 10-K text. Use ONLY the text provided in the "
    "message — never outside knowledge. Quote the source verbatim and report the "
    "page from the [page N] tag the value appears under. Reply with JSON only."
)


def _load_env():
    """Load KEY=VALUE lines from a local .env, if present (no dependency)."""
    path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def make_client():
    _load_env()
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("Set ANTHROPIC_API_KEY (env var or .env) to run extraction.")
    return anthropic.Anthropic(api_key=key)


def extract_variable(client, variable, chunks):
    """Return a list of {label, value, page, source_text} for one variable."""
    context = "\n\n".join(f"[page {c['page']}] {c['text']}" for c in chunks)
    prompt = (
        f"{variable['instruction']}\n\n"
        "Return a JSON array of exactly 5 objects, one per value, each shaped:\n"
        '{"label": "<which value this is>", "value": "<the number or name>", '
        '"page": <integer page from the [page N] tag>, '
        '"source_text": "<short verbatim quote from the text that contains the value>"}\n\n'
        f"TEXT:\n{context}\n\nJSON:"
    )
    msg = client.messages.create(
        model=config.MODEL, max_tokens=config.MAX_TOKENS,
        system=SYSTEM, messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [o for o in data if isinstance(o, dict)]
