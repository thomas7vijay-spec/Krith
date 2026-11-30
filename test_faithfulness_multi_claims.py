import unittest
from unittest.mock import patch

from faithfulness_checker import audit_answer_faithfulness


class TestMultiClaimFaithfulnessAudit(unittest.TestCase):

    def setUp(self):
        self.chunks = [
            {
                "text": "The retriever finds documents relevant to a query.",
                "metadata": {
                    "source": "AI Engineering.pdf",
                    "page": 12,
                },
            },
            {
                "text": (
                    "The generator produces an answer using retrieved context."
                ),
                "metadata": {
                    "source": "AI Engineering.pdf",
                    "page": 15,
                },
            },
        ]

    @patch(
        "faithfulness_checker._verify_claim_with_ollama",
        side_effect=[
            {
                "verdict": "SUPPORTED",
                "reason": "The evidence supports the retriever claim.",
            },
            {
                "verdict": "INSUFFICIENT",
                "reason": (
                    "The evidence does not establish that every answer "
                    "is correct."
                ),
            },
        ],
    )
    def test_two_claims_keep_separate_citations(self, mock_verify):
        answer = (
            "The retriever finds relevant documents. "
            "[Source: AI Engineering.pdf, Page: 12] "
            "The generator always produces correct answers. "
            "[Source: AI Engineering.pdf, Page: 15]"
        )

        report = audit_answer_faithfulness(answer, self.chunks)

        self.assertEqual(report["total_claims"], 2)
        self.assertEqual(report["supported_claims"], 1)
        self.assertEqual(report["contradicted_claims"], 0)
        self.assertEqual(report["insufficient_claims"], 1)

        first_claim = report["claims"][0]
        second_claim = report["claims"][1]

        self.assertEqual(first_claim["verdict"], "SUPPORTED")
        self.assertEqual(
            first_claim["citations"],
            [{"source": "AI Engineering.pdf", "page": "12"}],
        )

        self.assertEqual(second_claim["verdict"], "INSUFFICIENT")
        self.assertEqual(
            second_claim["citations"],
            [{"source": "AI Engineering.pdf", "page": "15"}],
        )

        self.assertEqual(mock_verify.call_count, 2)

        first_call = mock_verify.call_args_list[0]
        second_call = mock_verify.call_args_list[1]

        self.assertEqual(
            first_call.args[1],
            ["The retriever finds documents relevant to a query."],
        )
        self.assertEqual(
            second_call.args[1],
            ["The generator produces an answer using retrieved context."],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
