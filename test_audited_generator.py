
import unittest
from unittest.mock import patch

from audited_generator import generate_audited_answer


class TestAuditedAnswerGeneration(unittest.TestCase):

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

    def test_supported_answer_is_accepted(self):
        with patch(
            "audited_generator._generate_answer_with_evidence"
        ) as mock_generate, patch(
            "audited_generator.audit_answer_faithfulness"
        ) as mock_audit:

            mock_generate.return_value = {
                "raw_answer": "The retriever finds relevant documents [E1].",
                "resolved_answer": (
                    "The retriever finds relevant documents. "
                    "[Source: AI Engineering.pdf, Page: 12]"
                ),
                "evidence_map": {"E1": ("AI Engineering.pdf", "12")},
                "passage_map": {
                    "E1": {
                        "text": self.chunks[0]["text"],
                        "source": "AI Engineering.pdf",
                        "page": 12,
                    }
                },
            }

            mock_audit.return_value = {
                "total_claims": 1,
                "supported_claims": 1,
                "contradicted_claims": 0,
                "insufficient_claims": 0,
                "claims": [
                    {
                        "claim": (
                            "The retriever finds relevant documents."
                        ),
                        "citation_status": "VALID",
                        "verdict": "SUPPORTED",
                        "reason": "Supported by the evidence.",
                    }
                ],
            }

            result = generate_audited_answer(
                "What does the retriever do?",
                self.chunks,
                pdf_evidence_sufficient=True,
            )

        self.assertTrue(result["accepted"])
        self.assertEqual(result["status"], "AUDIT_PASSED")
        self.assertEqual(result["generation_mode"], "complete")

        mock_generate.assert_called_once()
        mock_audit.assert_called_once()
        self.assertTrue(
            mock_audit.call_args.kwargs["require_evidence_ids"]
        )
        self.assertEqual(
            mock_audit.call_args.kwargs["evidence_map"],
            mock_generate.return_value["passage_map"],
        )
        self.assertNotIn("[E1]", result["answer"])

    def test_unsupported_answer_is_rejected(self):
        with patch(
            "audited_generator._generate_answer_with_evidence"
        ) as mock_generate, patch(
            "audited_generator.audit_answer_faithfulness"
        ) as mock_audit, patch(
            "audited_generator._repair_failed_answer"
        ) as mock_repair:

            mock_generate.return_value = {
                "raw_answer": "The retriever uses cosine similarity [E1].",
                "resolved_answer": (
                    "The retriever uses cosine similarity. "
                    "[Source: AI Engineering.pdf, Page: 12]"
                ),
                "evidence_map": {"E1": ("AI Engineering.pdf", "12")},
                "passage_map": {
                    "E1": {
                        "text": self.chunks[0]["text"],
                        "source": "AI Engineering.pdf",
                        "page": 12,
                    }
                },
            }

            mock_audit.return_value = {
                "total_claims": 1,
                "supported_claims": 0,
                "contradicted_claims": 0,
                "insufficient_claims": 1,
                "claims": [
                    {
                        "claim": (
                            "The retriever uses cosine similarity."
                        ),
                        "citation_status": "VALID",
                        "verdict": "INSUFFICIENT",
                        "reason": (
                            "The evidence does not establish this."
                        ),
                    }
                ],
            }

            # Simulate a repair that still cannot be verified.
            mock_repair.return_value = {
                "raw_answer": "The retriever uses cosine similarity [E1].",
                "resolved_answer": (
                    "The retriever uses cosine similarity. "
                    "[Source: AI Engineering.pdf, Page: 12]"
                ),
            }

            result = generate_audited_answer(
                "How does the retriever work?",
                self.chunks,
                pdf_evidence_sufficient=True,
            )

        self.assertFalse(result["accepted"])
        self.assertEqual(
            result["status"],
            "FAITHFULNESS_AUDIT_FAILED",
        )
        self.assertNotIn(
            "uses cosine similarity",
            result["answer"],
        )

        mock_repair.assert_called_once()

        # The original and repaired answers must both be audited.
        self.assertEqual(mock_audit.call_count, 2)

    @patch("audited_generator.search_web")
    def test_insufficient_pdf_evidence_abstains_safely(
        self,
        mock_search,
    ):
        mock_search.return_value = []

        result = generate_audited_answer(
            "What does the retriever do, and how does it rank?",
            self.chunks,
            pdf_evidence_sufficient=False,
        )

        self.assertTrue(result["accepted"])
        self.assertEqual(
            result["status"],
            "PDF_EVIDENCE_INSUFFICIENT",
        )
        self.assertEqual(result["generation_mode"], "partial")
        self.assertIsNone(result["audit"])

        self.assertIn(
            "do not establish an answer",
            result["answer"],
        )

        self.assertEqual(
            result["web_research"]["status"],
            "NO_WEB_RESULTS",
        )

        mock_search.assert_called_once()

    @patch("audited_generator.search_web")
    @patch("audited_generator.generate_web_answer")
    def test_web_research_remains_separate_from_pdf_answer(
        self,
        mock_generate_web,
        mock_search,
    ):
        mock_search.return_value = [
            {
                "title": "Example source",
                "url": "https://example.com/source",
                "content": "Example web evidence.",
                "source": "web",
            }
        ]

        mock_generate_web.return_value = (
            "SEPARATE WEB RESEARCH:\n"
            "The retrieved web evidence does not establish the answer."
        )

        result = generate_audited_answer(
            "What does the retriever do, and how does it rank?",
            self.chunks,
            pdf_evidence_sufficient=False,
        )

        self.assertTrue(result["accepted"])
        self.assertEqual(
            result["status"],
            "PDF_EVIDENCE_INSUFFICIENT",
        )
        self.assertIsNone(result["audit"])

        self.assertIn(
            "do not establish an answer",
            result["answer"],
        )

        self.assertEqual(
            result["web_research"]["status"],
            "WEB_RESEARCH_COMPLETED",
        )

        self.assertIn(
            "SEPARATE WEB RESEARCH",
            result["web_research"]["answer"],
        )

        mock_search.assert_called_once()
        mock_generate_web.assert_called_once_with(
            "What does the retriever do, and how does it rank?",
            mock_search.return_value,
        )

    def test_empty_retrieval_fails_safely(self):
        result = generate_audited_answer(
            "What does the retriever do?",
            [],
            pdf_evidence_sufficient=True,
        )

        self.assertFalse(result["accepted"])
        self.assertEqual(
            result["status"],
            "NO_RETRIEVED_EVIDENCE",
        )

    def test_failed_answer_is_accepted_only_after_successful_repair(
        self,
    ):
        original_raw_answer = (
            "The retriever uses cosine similarity [E1]."
        )
        original_resolved_answer = (
            "The retriever uses cosine similarity. "
            "[Source: AI Engineering.pdf, Page: 12]"
        )
        repaired_raw_answer = (
            "The retriever finds documents relevant to a query [E1]."
        )
        repaired_resolved_answer = (
            "The retriever finds documents relevant to a query. "
            "[Source: AI Engineering.pdf, Page: 12]"
        )

        failed_audit = {
            "total_claims": 1,
            "supported_claims": 0,
            "contradicted_claims": 0,
            "insufficient_claims": 1,
            "claims": [
                {
                    "claim": (
                        "The retriever uses cosine similarity."
                    ),
                    "citation_status": "VALID",
                    "verdict": "INSUFFICIENT",
                    "reason": (
                        "The evidence does not establish this."
                    ),
                }
            ],
        }

        passed_audit = {
            "total_claims": 1,
            "supported_claims": 1,
            "contradicted_claims": 0,
            "insufficient_claims": 0,
            "claims": [
                {
                    "claim": (
                        "The retriever finds documents relevant "
                        "to a query."
                    ),
                    "citation_status": "VALID",
                    "verdict": "SUPPORTED",
                    "reason": "Supported by the evidence.",
                }
            ],
        }

        generation_result = {
            "raw_answer": original_raw_answer,
            "resolved_answer": original_resolved_answer,
            "evidence_map": {"E1": ("AI Engineering.pdf", "12")},
            "passage_map": {
                "E1": {
                    "text": self.chunks[0]["text"],
                    "source": "AI Engineering.pdf",
                    "page": 12,
                }
            },
        }

        repair_result = {
            "raw_answer": repaired_raw_answer,
            "resolved_answer": repaired_resolved_answer,
        }

        with patch(
            "audited_generator._generate_answer_with_evidence",
            return_value=generation_result,
        ) as mock_generate, patch(
            "audited_generator._repair_failed_answer",
            return_value=repair_result,
        ) as mock_repair, patch(
            "audited_generator.audit_answer_faithfulness",
            side_effect=[failed_audit, passed_audit],
        ) as mock_audit:

            result = generate_audited_answer(
                "What does the retriever do?",
                self.chunks,
                pdf_evidence_sufficient=True,
            )

        self.assertTrue(result["accepted"])
        self.assertEqual(result["status"], "AUDIT_PASSED")
        self.assertEqual(result["answer"], repaired_resolved_answer)
        self.assertNotIn("[E1]", result["answer"])
        self.assertEqual(result["audit"], passed_audit)

        mock_repair.assert_called_once()
        self.assertEqual(mock_audit.call_count, 2)

        original_passage_map = generation_result["passage_map"]

        for audit_call in mock_audit.call_args_list:
            self.assertTrue(
                audit_call.kwargs["require_evidence_ids"]
            )
            self.assertEqual(
                audit_call.kwargs["evidence_map"],
                original_passage_map,
            )

        repair_kwargs = mock_repair.call_args.kwargs
        self.assertEqual(
            repair_kwargs["evidence_map"],
            generation_result["evidence_map"],
        )
        self.assertEqual(
            repair_kwargs["passage_map"],
            original_passage_map,
        )
        self.assertEqual(
            repair_kwargs["previous_answer"],
            original_raw_answer,
        )


if __name__ == "__main__":
    unittest.main()
