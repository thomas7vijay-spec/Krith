import unittest
from unittest.mock import patch

from faithfulness_checker import audit_answer_faithfulness


class TestValidCitationUnsupportedClaim(unittest.TestCase):
    """
    Verify that a syntactically valid citation does not automatically make
    an unsupported claim faithful to its cited evidence.

    The faithfulness verdict is mocked here so this test checks the audit
    pipeline's behavior, not the live model's judgment.
    """

    def setUp(self):
        self.evidence = [
            {
                "text": (
                    "The retriever searches the knowledge base for information "
                    "relevant to a query."
                ),
                "metadata": {
                    "source": "AI Engineering.pdf",
                    "page": 12,
                },
            }
        ]

    @patch(
        "faithfulness_checker._verify_claim_with_ollama",
        return_value={
            "verdict": "INSUFFICIENT",
            "reason": (
                "The passage describes relevant-information retrieval but "
                "does not establish that cosine similarity is used."
            ),
        },
    )
    def test_valid_citation_does_not_make_unsupported_claim_supported(
        self,
        mock_verify,
    ):
        answer = (
            "The retriever uses cosine similarity to rank documents. "
            "[Source: AI Engineering.pdf, Page: 12]"
        )

        report = audit_answer_faithfulness(answer, self.evidence)

        self.assertEqual(report["total_claims"], 1)
        self.assertEqual(report["supported_claims"], 0)
        self.assertEqual(report["contradicted_claims"], 0)
        self.assertEqual(report["insufficient_claims"], 1)

        claim = report["claims"][0]
        self.assertEqual(claim["verdict"], "INSUFFICIENT")
        self.assertEqual(
            claim["citations"],
            [{"source": "AI Engineering.pdf", "page": "12"}],
        )

        # The citation should resolve to the supplied evidence passage,
        # which is then used for the faithfulness check.
        mock_verify.assert_called_once_with(
            "The retriever uses cosine similarity to rank documents.",
            [
                (
                    "The retriever searches the knowledge base for information "
                    "relevant to a query."
                )
            ],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
