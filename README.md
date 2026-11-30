# Krith — AI-Powered Reading Companion

**Independent AI Engineering Project | Active Development**

## Overview

Krith is a local-first AI reading companion designed to make digital reading more interactive, engaging and evidence-grounded.

The motivation behind Krith is to bridge the gap between traditional book reading and digital documents by developing an intelligent companion that helps readers understand, explore and interact with information.

## Current Capabilities

- PDF extraction and document indexing
- Semantic and keyword-based retrieval
- Hybrid retrieval using dense embeddings and BM25
- FAISS vector search
- Cross-encoder reranking
- Local LLM integration through Ollama
- Page-level citations and evidence validation
- Faithfulness checking and abstention mechanisms
- Desktop interface and FastAPI backend

When a generated answer fails validation, the demonstrated desktop workflow falls back to an excerpt from the PDF.

## Technical Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Vector Search | FAISS |
| Keyword Retrieval | BM25 |
| Embeddings | Sentence Transformers |
| Reranking | Cross-Encoder |
| Local LLM | Ollama, Llama 3.1 |
| Backend | FastAPI |
| Testing | Pytest |
| Version Control | Git, GitHub |

## Evaluation and Validation

I compared keyword, dense and hybrid retrieval on a question set to determine whether each approach retrieved the passages required to answer questions.

I also evaluated answer support separately because a citation can point to the correct page without supporting the complete generated claim.

The project emphasizes evidence-grounded responses, retrieval quality and responsible handling of unsupported answers.

## Where to Look

- `mission_14_32/app/run_desktop.py` — Desktop entry point
- `test_valid_citation_unsupported_claim.py` — Unsupported claim validation
- `test_passage_attribution.py` — Claim-to-passage attribution tests
- `faithfulness
