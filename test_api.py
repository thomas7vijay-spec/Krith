import re
import sys
import types
import unittest
from unittest.mock import patch

# --------------------------------------------------
# ISOLATE HEAVY ML DEPENDENCIES
# --------------------------------------------------

hybrid = types.ModuleType("ingestion.hybrid_retriever")
hybrid.HybridRetriever = object
sys.modules["ingestion.hybrid_retriever"] = hybrid

reranker_module = types.ModuleType("reranker")
reranker_module.rerank_chunks = lambda **kwargs: []
sys.modules["reranker"] = reranker_module

from fastapi.testclient import TestClient
import app


class FakeRetriever:

    def retrieve(self, **kwargs):
        return [
            {
                "text": "RAG combines retrieval and generation.",
                "metadata": {
                    "source": "AI Engineering.pdf",
                    "page": 12,
                },
                "score": 0.91,
            }
        ]


class TestKrithAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app.app)

    def setUp(self):
        app.STATE["retriever"] = FakeRetriever()

        self.chunks = [
            {
                "text": "RAG combines retrieval and generation.",
                "metadata": {
                    "source": "AI Engineering.pdf",
                    "page": 12,
                },
                "score": 0.91,
                "rerank_score": 0.98,
            }
        ]

    def request_api(self, evidence_sufficient, result):
        with (
            patch.object(
                app,
                "rerank_chunks",
                return_value=self.chunks,
            ),
            patch.object(
                app,
                "assess_pdf_evidence",
                return_value=evidence_sufficient,
            ),
            patch.object(
                app,
                "generate_audited_answer",
                return_value=result,
            ),
        ):
            return self.client.post(
                "/ask",
                json={"question": "What is RAG?"},
            )

    def test_verified_answer_preserves_readable_citation(self):

        result = {
            "accepted": True,
            "answer": (
                "RAG combines retrieval and generation "
                "(AI Engineering.pdf, page 12)."
            ),
            "audit": {
                "claims": [
                    {
                        "claim": "RAG combines retrieval and generation.",
                        "citation_status": "VALID",
                        "verdict": "SUPPORTED",
                    }
                ]
            },
            "status": "AUDIT_PASSED",
            "generation_mode": "complete",
            "web_research": None,
        }

        response = self.request_api(True, result)

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertTrue(data["accepted"])
        self.assertEqual(data["status"], "AUDIT_PASSED")
        self.assertIn("AI Engineering.pdf", data["answer"])
        self.assertNotRegex(data["answer"], r"\[E\d+\]")

    def test_safe_abstention_is_preserved(self):

        message = (
            "The supplied PDF passages do not establish "
            "an answer to this question."
        )

        result = {
            "accepted": True,
            "answer": message,
            "audit": None,
            "status": "PDF_EVIDENCE_INSUFFICIENT",
            "generation_mode": "partial",
            "web_research": None,
        }

        response = self.request_api(False, result)

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertTrue(data["accepted"])
        self.assertEqual(data["answer"], message)
        self.assertEqual(
            data["status"],
            "PDF_EVIDENCE_INSUFFICIENT",
        )

    def test_failed_audit_preserves_safe_rejection(self):

        message = (
            "I couldn't verify every factual claim in the "
            "generated answer against the cited PDF evidence. "
            "Please try a narrower question or inspect "
            "the relevant passages."
        )

        result = {
            "accepted": False,
            "answer": message,
            "audit": {"claims": []},
            "status": "FAITHFULNESS_AUDIT_FAILED",
            "generation_mode": "complete",
            "web_research": None,
        }

        response = self.request_api(True, result)

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertFalse(data["accepted"])
        self.assertEqual(data["answer"], message)
        self.assertEqual(
            data["status"],
            "FAITHFULNESS_AUDIT_FAILED",
        )

    def test_internal_evidence_ids_are_not_exposed(self):

        result = {
            "accepted": True,
            "answer": "The answer is supported by [E1].",
            "audit": {
                "claims": [
                    {
                        "claim": "The answer is supported by [E1].",
                        "citation_status": "VALID",
                        "verdict": "SUPPORTED",
                    }
                ]
            },
            "status": "AUDIT_PASSED",
            "generation_mode": "complete",
            "web_research": None,
        }

        response = self.request_api(True, result)

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json(),
            {"detail": "Krith could not process the question."},
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
