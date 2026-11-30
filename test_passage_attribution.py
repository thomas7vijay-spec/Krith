import unittest
from unittest.mock import patch

from faithfulness_checker import audit_answer_faithfulness


class TestPassageAttribution(unittest.TestCase):

    def setUp(self):
        self.chunks = [
            {
                "text": "The retriever finds documents relevant to a query.",
                "metadata": {
                    "source": "AI Engineering.pdf",
                    "page": 280,
                },
            },
            {
                "text": "The original RAG paper trained the retriever and generator jointly.",
                "metadata": {
                    "source": "AI Engineering.pdf",
                    "page": 280,
                },
            },
        ]

        self.evidence_map = {
            "E1": {
                "text": self.chunks[0]["text"],
                "source": "AI Engineering.pdf",
                "page": "280",
            },
            "E2": {
                "text": self.chunks[1]["text"],
                "source": "AI Engineering.pdf",
                "page": "280",
            },
        }

    def _audit(self, answer):
        return audit_answer_faithfulness(
            answer,
            self.chunks,
            evidence_map=self.evidence_map,
            require_evidence_ids=True,
        )

    @patch(
        "faithfulness_checker._verify_claim_with_ollama",
        return_value={
            "verdict": "SUPPORTED",
            "reason": "Supported by the exact passage.",
        },
    )
    def test_same_page_claims_use_only_their_cited_passages(
        self, mock_verify
    ):
        answer = (
            "The retriever finds relevant documents "
            "[Source: AI Engineering.pdf, Page: 280] [E1]\n"
            "The original RAG paper trained both components jointly "
            "[Source: AI Engineering.pdf, Page: 280] [E2]"
        )

        report = self._audit(answer)

        self.assertEqual(report["total_claims"], 2)
        self.assertEqual(mock_verify.call_count, 2)

        self.assertEqual(
            mock_verify.call_args_list[0].args[1],
            [self.chunks[0]["text"]],
        )

        self.assertEqual(
            mock_verify.call_args_list[1].args[1],
            [self.chunks[1]["text"]],
        )

    @patch("faithfulness_checker._verify_claim_with_ollama")
    def test_unknown_evidence_id_is_rejected(self, mock_verify):
        answer = (
            "The retriever finds relevant documents "
            "[Source: AI Engineering.pdf, Page: 280] [E99]"
        )

        report = self._audit(answer)

        self.assertEqual(
            report["claims"][0]["citation_status"],
            "INVALID_EVIDENCE_ID",
        )
        self.assertEqual(
            report["claims"][0]["verdict"],
            "INSUFFICIENT",
        )
        mock_verify.assert_not_called()

    @patch("faithfulness_checker._verify_claim_with_ollama")
    def test_missing_evidence_id_is_rejected(self, mock_verify):
        answer = (
            "The retriever finds relevant documents "
            "[Source: AI Engineering.pdf, Page: 280]"
        )

        report = self._audit(answer)

        self.assertEqual(
            report["claims"][0]["citation_status"],
            "MISSING_EVIDENCE_ID",
        )
        self.assertEqual(
            report["claims"][0]["verdict"],
            "INSUFFICIENT",
        )
        mock_verify.assert_not_called()

    @patch("faithfulness_checker._verify_claim_with_ollama")
    def test_mismatched_page_citation_is_rejected(self, mock_verify):
        answer = (
            "The retriever finds relevant documents "
            "[Source: AI Engineering.pdf, Page: 281] [E1]"
        )

        report = self._audit(answer)

        self.assertEqual(
            report["claims"][0]["citation_status"],
            "CITATION_EVIDENCE_MISMATCH",
        )
        self.assertEqual(
            report["claims"][0]["verdict"],
            "INSUFFICIENT",
        )
        mock_verify.assert_not_called()

    @patch(
        "faithfulness_checker._verify_claim_with_ollama",
        return_value={
            "verdict": "SUPPORTED",
            "reason": "Supported by both passages.",
        },
    )
    def test_grouped_evidence_ids_use_only_referenced_passages(
        self, mock_verify
    ):
        answer = (
            "The RAG system uses retrieval and generation "
            "[Source: AI Engineering.pdf, Page: 280] [E1, E2]"
        )

        report = self._audit(answer)

        self.assertEqual(report["total_claims"], 1)
        self.assertEqual(mock_verify.call_count, 1)

        self.assertEqual(
            mock_verify.call_args.args[1],
            [
                self.chunks[0]["text"],
                self.chunks[1]["text"],
            ],
        )

    @patch(
        "faithfulness_checker._verify_claim_with_ollama",
        return_value={
            "verdict": "SUPPORTED",
            "reason": "Legacy verification.",
        },
    )
    def test_legacy_mode_still_uses_page_level_evidence(
        self, mock_verify
    ):
        answer = (
            "The retriever finds relevant documents "
            "[Source: AI Engineering.pdf, Page: 280]"
        )

        report = audit_answer_faithfulness(
            answer,
            self.chunks,
        )

        self.assertEqual(report["total_claims"], 1)
        self.assertEqual(
            report["claims"][0]["citation_status"],
            "VALID",
        )

        # Legacy mode intentionally retains page-level behaviour.
        self.assertEqual(
            mock_verify.call_args.args[1],
            [
                self.chunks[0]["text"],
                self.chunks[1]["text"],
            ],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)