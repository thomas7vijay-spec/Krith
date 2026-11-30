
import unittest

from faithfulness_checker import (
    _build_evidence_index,
    _extract_citations,
    _get_source_page,
    _remove_citations,
    _split_into_claims,
)


class TestFaithfulnessChecker(unittest.TestCase):

    def setUp(self):
        self.chunks = [
            {
                "text": (
                    "A RAG system combines a retriever and a generator. "
                    "The retriever finds relevant information."
                ),
                "metadata": {
                    "source": "AI Engineering.pdf",
                    "page": 193,
                },
            },
            {
                "text": (
                    "The generator uses the retrieved context to produce "
                    "an answer."
                ),
                "metadata": {
                    "source": "AI Engineering.pdf",
                    "page": 194,
                },
            },
        ]

    def test_source_and_page_extraction(self):
        result = _get_source_page(self.chunks[0])

        self.assertEqual(
            result,
            ("AI Engineering.pdf", "193"),
        )

    def test_evidence_index_keeps_passage_text(self):
        index = _build_evidence_index(self.chunks)

        self.assertIn(("AI Engineering.pdf", "193"), index)
        self.assertIn(("AI Engineering.pdf", "194"), index)

        self.assertIn(
            "retriever",
            index[("AI Engineering.pdf", "193")][0],
        )

    def test_citation_extraction(self):
        claim = (
            "A RAG system uses a retriever. "
            "[Source: AI Engineering.pdf, Page: 193]"
        )

        citations = _extract_citations(claim)

        self.assertEqual(
            citations,
            [("AI Engineering.pdf", "193")],
        )

    def test_citation_removal(self):
        claim = (
            "A RAG system uses a retriever. "
            "[Source: AI Engineering.pdf, Page: 193]"
        )

        result = _remove_citations(claim)

        self.assertEqual(
            result,
            "A RAG system uses a retriever.",
        )

    def test_sentence_splitting(self):
        answer = (
            "A retriever finds relevant information. "
            "A generator produces an answer."
        )

        claims = _split_into_claims(answer)

        self.assertEqual(len(claims), 2)

    def test_missing_page_metadata_is_not_trusted(self):
        chunk = {
            "text": "Some passage text.",
            "metadata": {"source": "AI Engineering.pdf"},
        }

        index = _build_evidence_index([chunk])

        self.assertEqual(index, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)