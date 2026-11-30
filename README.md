# Krith — AI-Powered PDF Assistant

Krith is a local PDF assistant that retrieves passages from an indexed document
and answers questions with page citations. When a generated answer fails
validation, the desktop demo falls back to an excerpt from the PDF.

## How I evaluated it

I compared keyword, dense, and hybrid retrieval on a question set to see
whether each method found the passages needed to answer. I also tested answer
support separately: a citation can point to the correct page even when the
passage does not support the full claim.

## Where to look

- `mission_14_32/app/run_desktop.py` — desktop entry point
- `test_valid_citation_unsupported_claim.py` — tests for a cited but unsupported claim
- `test_passage_attribution.py` — tests for linking claims to passages
- `requirements.txt` — Python dependencies

The demonstrated desktop workflow used a pre-indexed PDF and local model
assets. Those assets are separate from this source snapshot.
