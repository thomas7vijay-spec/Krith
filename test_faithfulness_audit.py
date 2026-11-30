
import unittest
from unittest.mock import patch

from faithfulness_checker import audit_answer_faithfulness


class TestFullAnswerFaithfulnessAudit(unittest.TestCase):

    def setUp(self):
        self.chunks = [
            {
                "text": "The retriever finds documents relevant to a query.",
                "metadata": {
                    "source": "AI Engineering.pdf",
                    "page": 12,
                },
            }
        ]

    def test_missing_citation(self):
        answer = "The retriever finds relevant documents."

        report = audit_answer_faithfulness(
            answer,
            self.chunks,
        )

        self.assertEqual(report["total_claims"], 1)
        self.assertEqual(
            report["claims"][0]["citation_status"],
            "MISSING_CITATION",
        )
        self.assertEqual(
            report["claims"][0]["verdict"],
            "INSUFFICIENT",
        )

    def test_invalid_citation(self):
        answer = (
            "The retriever finds relevant documents. "
            "[Source: Unknown.pdf, Page: 99]"
        )

        report = audit_answer_faithfulness(
            answer,
            self.chunks,
        )

        self.assertEqual(report["total_claims"], 1)
        self.assertEqual(
            report["claims"][0]["citation_status"],
            "INVALID_CITATION",
        )

    @patch(
        "faithfulness_checker._verify_claim_with_ollama",
        return_value={
            "verdict": "SUPPORTED",
            "reason": "The supplied evidence supports the claim.",
        },
    )
    def test_valid_citation_and_supported_claim(self, mock_verify):
        answer = (
            "The retriever finds relevant documents. "
            "[Source: AI Engineering.pdf, Page: 12]"
        )

        report = audit_answer_faithfulness(
            answer,
            self.chunks,
        )

        self.assertEqual(report["total_claims"], 1)
        self.assertEqual(report["supported_claims"], 1)
        self.assertEqual(
            report["claims"][0]["citation_status"],
            "VALID",
        )
        self.assertEqual(
            report["claims"][0]["verdict"],
            "SUPPORTED",
        )
        mock_verify.assert_called_once()

    @patch(
        "faithfulness_checker._verify_claim_with_ollama",
        return_value={
            "verdict": "INSUFFICIENT",
            "reason": "The evidence does not establish the claim.",
        },
    )
    def test_valid_citation_does_not_guarantee_support(
        self,
        mock_verify,
    ):
        answer = (
            "The retriever uses cosine similarity. "
            "[Source: AI Engineering.pdf, Page: 12]"
        )

        report = audit_answer_faithfulness(
            answer,
            self.chunks,
        )

        self.assertEqual(report["total_claims"], 1)
        self.assertEqual(report["insufficient_claims"], 1)
        self.assertEqual(
            report["claims"][0]["citation_status"],
            "VALID",
        )
        self.assertEqual(
            report["claims"][0]["verdict"],
            "INSUFFICIENT",
        )
        mock_verify.assert_called_once()

    def test_empty_answer(self):
        report = audit_answer_faithfulness(
            "",
            self.chunks,
        )

        self.assertEqual(report["total_claims"], 0)
        self.assertEqual(report["supported_claims"], 0)
        self.assertEqual(report["contradicted_claims"], 0)
        self.assertEqual(report["insufficient_claims"], 0)
        self.assertEqual(report["claims"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)