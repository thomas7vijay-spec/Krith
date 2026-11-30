# Krith - AI-Powered Reading Companion

**Independent AI Engineering Project | Active Development**

## Overview

Krith is a local-first AI reading companion designed to make digital reading more interactive, engaging and evidence-grounded.

The motivation behind Krith is to bridge the gap between traditional book reading and digital documents through an intelligent reading companion.

## Technical Components

- Python
- Retrieval-Augmented Generation (RAG)
- FAISS vector search
- BM25 keyword retrieval
- Hybrid retrieval
- Sentence Transformers
- Cross-encoder reranking
- Ollama and Llama 3.1 integration
- FastAPI
- Citation validation
- Faithfulness checking
- Automated testing

## Evaluation and Validation

I compared keyword, dense and hybrid retrieval to determine which approach retrieves the passages required to answer questions.

I also evaluated answer support separately because a citation can point to the correct page without supporting the complete generated claim.

When a generated answer fails validation, the demonstrated desktop workflow falls back to an excerpt from the PDF.

## Where to Look

- `mission_14_32/app/run_desktop.py` - Desktop entry point
- `test_valid_citation_unsupported_claim.py` - Unsupported claim validation
- `test_passage_attribution.py` - Passage attribution tests
- `faithfulness_checker.py` - Faithfulness validation
- `generator.py` - Generation pipeline
- `requirements.txt` - Python dependencies

## Future Development

- Reliable end-to-end local LLM inference
- Voice interaction
- Reading timers and break reminders
- Contextual reading memory
- Personalized explanations
- Enhanced desktop reading experience

## Project Status

Krith is an independently led AI engineering project currently under active development.

The demonstrated desktop workflow uses a pre-indexed PDF and local model assets. These assets are separate from this source snapshot.

Full end-to-end live inference validation remains ongoing.

## Author

Thomas Vijay I
