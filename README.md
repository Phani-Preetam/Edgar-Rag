# File value extraction with LLM

Pull structured values out of AIG's FY2019 Form 10-K and prove each one came from
the document. For every value the model returns the **page** and a **verbatim
quote**, and we check that quote against the filing text.

- **Document:** American International Group, FY2019 Form 10-K (CIK 5272), from the
  HuggingFace `eloukas/edgar-corpus` dataset.
- **Model:** Anthropic Claude (`claude-sonnet-5`) via the Messages API.

## What it extracts

3 numeric + 2 categorical variables, 5 values each (25 total):

| Variable | Type | Values |
|----------|------|--------|
| General Insurance ratios, FY2019 | numeric | loss / acquisition / general-operating-expense / expense / combined ratio |
| General Insurance ratios, FY2018 | numeric | same five ratios, prior-year column |
| Property counts | numeric | U.S. offices, foreign offices, foreign countries, owned U.S. buildings, foreign countries with owned offices |
| Operating segments | categorical | North America, International, Individual Retirement, Group Retirement, Life Insurance |
| Countries with owned offices | categorical | Bermuda, Ecuador, Japan, Mexico, the UK |

## How it works

1. **Load** the filing from edgar-corpus (cached in `data/`). edgar-corpus has no
   real pages, so we read the printed page footers it keeps
   (`AIG | 2019 Form 10-K 75`) to tag every chunk with a page number.
2. **Retrieve** the most relevant chunks per variable with TF-IDF cosine similarity.
3. **Extract** with Claude: for each value it returns `{value, page, source_text}`,
   quoting the filing verbatim (`extract.py`).
4. **Verify**: we search the returned quote in the document. If it's there the value
   is grounded, and the page is taken from where the quote actually sits.
5. **Score** each value against hand-checked ground truth (`config.py`).

## Run

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
python main.py
```

Output: `results/aig_extractions.csv` with, per value —
`variable, observation, ground_truth, extracted, value_match, page,
text_found_in_document, source_text` — plus a printed accuracy / verification summary.

## Files

```
config.py     settings, the 5 variables, and ground truth
document.py   load the filing, page-tag it, TF-IDF retrieval
extract.py    Claude call -> value + page + source quote
main.py       run everything, verify quotes, score, write results
```

Notes: page numbers come from the filing's own page-footer markers, so they reflect
the printed 10-K. Values were chosen from text that survives in edgar-corpus prose
(it strips most financial-statement tables).
