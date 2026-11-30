
import unittest
from unittest.mock import patch

from audited_generator import generate_audited_answer


class TestWebFallbackIntegration(unittest.TestCase):

    def setUp(self):
        self.question = "What ranking algorithm does the retriever use?"

        self.chunks = [
            {
                "text": "The retriever finds documents relevant to a query.",
                "metadata": {
                    "source": "AI Engineering.pdf",
                    "page": 12,
                },
            }
        ]

        self.supported_audit = {
            "total_claims": 1,
            "supported_claims": 1,
            "contradicted_claims": 0,
            "insufficient_claims": 0,
            "claims": [
                {
                    "claim": "The retriever finds relevant documents.",
                    "citation_status": "VALID",
                    "verdict": "SUPPORTED",
                    "reason": "Supported by the cited passage.",
                }
            ],
        }

        self.failed_audit = {
            "total_claims": 1,
            "supported_claims": 0,
            "contradicted_claims": 0,
            "insufficient_claims": 1,
            "claims": [
                {
                    "claim": "The retriever uses algorithm X.",
                    "citation_status": "VALID",
                    "verdict": "INSUFFICIENT",
                    "reason": "The PDF does not establish this.",
                }
            ],
        }

    @patch("audited_generator.search_web")
    @patch("audited_generator.generate_web_answer")
    def test_insufficient_pdf_triggers_separate_web_research(
        self,
        mock_generate_web,
        mock_search,
    ):
        mock_search.return_value = [
            {
                "title": "Example source",
                "url": "https://example.com/source",
                "content": "Example search snippet.",
                "source": "web",
            }
        ]

        mock_generate_web.return_value = (
            "SEPARATE WEB RESEARCH:\n"
            "The available result does not establish the answer."
        )

        result = generate_audited_answer(
            self.question,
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
            result["generation_mode"],
            "partial",
        )

        mock_search.assert_called_once_with(self.question)
        mock_generate_web.assert_called_once_with(
            self.question,
            mock_search.return_value,
        )

        self.assertEqual(
            result["web_research"]["status"],
            "WEB_RESEARCH_COMPLETED",
        )
        self.assertIn(
            "SEPARATE WEB RESEARCH",
            result["web_research"]["answer"],
        )

    @patch("audited_generator.search_web")
    @patch("audited_generator.generate_web_answer")
    def test_empty_web_results_are_handled_safely(
        self,
        mock_generate_web,
        mock_search,
    ):
        mock_search.return_value = []

        result = generate_audited_answer(
            self.question,
            self.chunks,
            pdf_evidence_sufficient=False,
        )

        self.assertTrue(result["accepted"])
        self.assertEqual(
            result["status"],
            "PDF_EVIDENCE_INSUFFICIENT",
        )
        self.assertEqual(
            result["web_research"]["status"],
            "NO_WEB_RESULTS",
        )
        self.assertIn(
            "No usable web results",
            result["web_research"]["answer"],
        )

        mock_search.assert_called_once_with(self.question)
        mock_generate_web.assert_not_called()

    @patch("audited_generator.search_web")
    @patch("audited_generator.generate_web_answer")
    def test_web_search_failure_does_not_crash(
        self,
        mock_generate_web,
        mock_search,
    ):
        mock_search.side_effect = RuntimeError(
            "Simulated search failure"
        )

        result = generate_audited_answer(
            self.question,
            self.chunks,
            pdf_evidence_sufficient=False,
        )

        self.assertTrue(result["accepted"])
        self.assertEqual(
            result["status"],
            "PDF_EVIDENCE_INSUFFICIENT",
        )
        self.assertEqual(
            result["web_research"]["status"],
            "WEB_RESEARCH_FAILED",
        )
        self.assertIn(
            "Web research is unavailable",
            result["web_research"]["answer"],
        )

        self.assertIn(
            "do not establish an answer",
            result["answer"],
        )

        mock_generate_web.assert_not_called()

    @patch("audited_generator.search_web")
    @patch("audited_generator.audit_answer_faithfulness")
    @patch("audited_generator._generate_answer_with_evidence")
    def test_sufficient_pdf_does_not_trigger_web_search(
        self,
        mock_generate,
        mock_audit,
        mock_search,
    ):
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

        mock_audit.return_value = self.supported_audit

        result = generate_audited_answer(
            "What does the retriever do?",
            self.chunks,
            pdf_evidence_sufficient=True,
        )

        self.assertTrue(result["accepted"])
        self.assertEqual(result["status"], "AUDIT_PASSED")
        self.assertIsNone(result["web_research"])

        mock_search.assert_not_called()

    @patch("audited_generator.search_web")
    @patch("audited_generator.audit_answer_faithfulness")
    @patch("audited_generator._repair_failed_answer")
    @patch("audited_generator._generate_answer_with_evidence")
    def test_failed_pdf_audit_remains_rejected(
        self,
        mock_generate,
        mock_repair,
        mock_audit,
        mock_search,
    ):
        mock_generate.return_value = {
            "raw_answer": "The retriever uses algorithm X [E1].",
            "resolved_answer": (
                "The retriever uses algorithm X. "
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

        mock_repair.return_value = {
            "raw_answer": "The retriever uses algorithm X [E1].",
            "resolved_answer": (
                "The retriever uses algorithm X. "
                "[Source: AI Engineering.pdf, Page: 12]"
            ),
        }

        mock_audit.return_value = self.failed_audit

        result = generate_audited_answer(
            "What ranking algorithm does the retriever use?",
            self.chunks,
            pdf_evidence_sufficient=True,
        )

        self.assertFalse(result["accepted"])
        self.assertEqual(
            result["status"],
            "FAITHFULNESS_AUDIT_FAILED",
        )

        mock_search.assert_not_called()
        mock_repair.assert_called_once()
        self.assertEqual(mock_audit.call_count, 2)


if __name__ == "__main__":
    unittest.main()