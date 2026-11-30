
import json
import unittest
from unittest.mock import patch

from faithfulness_checker import _verify_claim_with_ollama


TEST_CASES = [
    {
        "name": "Partial support",
        "claim": (
            "The retriever finds relevant documents "
            "and ranks them by publication date."
        ),
        "evidence": [
            "The retriever searches the knowledge base "
            "to find documents relevant to the user's query."
        ],
        "expected": "INSUFFICIENT",
    },
    {
        "name": "Compound claim with unsupported detail",
        "claim": (
            "The generator uses retrieved context "
            "and always produces correct answers."
        ),
        "evidence": [
            "The generator uses retrieved context to produce an answer."
        ],
        "expected": "INSUFFICIENT",
    },
    {
        "name": "Direct contradiction",
        "claim": "The retriever never searches the knowledge base.",
        "evidence": [
            "The retriever searches the knowledge base "
            "to find relevant information."
        ],
        "expected": "CONTRADICTED",
    },
    {
        "name": "Insufficient algorithm evidence",
        "claim": "The retriever uses cosine similarity.",
        "evidence": [
            "The retriever finds documents relevant to a query."
        ],
        "expected": "INSUFFICIENT",
    },
    {
        "name": "Conflicting evidence",
        "claim": "The retriever uses cosine similarity.",
        "evidence": [
            "The retriever uses cosine similarity to compare embeddings.",
            "The retriever uses BM25 keyword scoring and does not use "
            "cosine similarity in this retrieval configuration.",
        ],
        "expected": "INSUFFICIENT",
    },
    {
        "name": "Supported paraphrase",
        "claim": (
            "The retriever searches for information "
            "relevant to a query."
        ),
        "evidence": [
            "The retriever finds documents relevant "
            "to the user's question."
        ],
        "expected": "SUPPORTED",
    },
    {
        "name": "Irrelevant evidence",
        "claim": "The retriever uses cosine similarity.",
        "evidence": [
            "The generator uses retrieved context "
            "to produce an answer."
        ],
        "expected": "INSUFFICIENT",
    },
    {
        "name": "Unsupported numerical detail",
        "claim": "The retriever returns exactly 10 documents.",
        "evidence": [
            "The retriever returns relevant documents."
        ],
        "expected": "INSUFFICIENT",
    },
    {
        "name": "Clear contradiction",
        "claim": "The generator uses retrieved context.",
        "evidence": [
            "The generator does not use retrieved context."
        ],
        "expected": "CONTRADICTED",
    },
    {
        "name": "Directly supported algorithm",
        "claim": "The retriever uses cosine similarity.",
        "evidence": [
            "The retriever compares embeddings using "
            "cosine similarity."
        ],
        "expected": "SUPPORTED",
    },
]


class TestChallengingFaithfulness(unittest.TestCase):

    def test_challenging_faithfulness_cases(self):
        """
        Test all ten claim scenarios without calling a live Ollama model.

        The expected verdict is supplied as a simulated model response.
        This tests response parsing and verdict handling, not the model's
        ability to reason about evidence.
        """
        for case in TEST_CASES:
            with self.subTest(case=case["name"]):
                simulated_response = json.dumps({
                    "verdict": case["expected"],
                    "reason": (
                        f"Simulated verdict for {case['name']}."
                    ),
                })

                with patch(
                    "faithfulness_checker._call_ollama",
                    return_value=simulated_response,
                ) as mock_ollama:

                    result = _verify_claim_with_ollama(
                        case["claim"],
                        case["evidence"],
                    )

                self.assertIsInstance(result, dict)
                self.assertEqual(
                    result["verdict"],
                    case["expected"],
                )
                self.assertTrue(result["reason"])

                self.assertLessEqual(mock_ollama.call_count, 1)

    def test_invalid_json_fails_safely(self):
        with patch(
            "faithfulness_checker._call_ollama",
            return_value="This is not valid JSON",
        ):
            result = _verify_claim_with_ollama(
                "The retriever uses cosine similarity.",
                ["The retriever finds relevant documents."],
            )

        self.assertEqual(result["verdict"], "INSUFFICIENT")
        self.assertTrue(result["reason"])

    def test_invalid_verdict_fails_safely(self):
        with patch(
            "faithfulness_checker._call_ollama",
            return_value=json.dumps({
                "verdict": "MAYBE",
                "reason": "Unrecognised verdict.",
            }),
        ):
            result = _verify_claim_with_ollama(
                "The retriever uses cosine similarity.",
                ["The retriever finds relevant documents."],
            )

        self.assertEqual(result["verdict"], "INSUFFICIENT")
        self.assertTrue(result["reason"])

    def test_ollama_runtime_error_fails_safely(self):
        with patch(
            "faithfulness_checker._call_ollama",
            side_effect=RuntimeError("Simulated model failure"),
        ):
            result = _verify_claim_with_ollama(
                "The retriever uses cosine similarity.",
                ["The retriever finds relevant documents."],
            )

        self.assertEqual(result["verdict"], "INSUFFICIENT")
        self.assertTrue(result["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
