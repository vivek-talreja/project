import re


class DocumentClassifier:

    def __init__(self):

        self.categories = {
            "transformers": [
                "transformer",
                "transformers",
                "attention mechanism",
                "self-attention",
                "bert",
                "gpt",
                "encoder",
                "decoder"
            ],

            "retrieval": [
                "retrieval",
                "information retrieval",
                "retrieval augmented generation",
                "retrieval-augmented generation",
                "rag",
                "bm25",
                "dense retrieval",
                "semantic search"
            ],

            "hallucination": [
                "hallucination",
                "hallucinations",
                "factuality",
                "faithfulness",
                "factual consistency",
                "unsupported claims"
            ],

            "nli_contradiction": [
                "natural language inference",
                "nli",
                "entailment",
                "contradiction",
                "contradictions",
                "conflicting evidence"
            ],

            "evaluation": [
                "evaluation",
                "evaluating",
                "benchmark",
                "benchmarking",
                "metrics",
                "assessment",
                "performance",
                "llm-as-a-judge"
            ]
        }

    def count_matches(self, text, keyword):

        pattern = r"\b" + re.escape(keyword) + r"\b"

        return len(
            re.findall(pattern, text, re.IGNORECASE)
        )

    def classify(self, document):

        title = document.title or ""

        # Use the beginning of the paper to reduce
        # influence from references and appendices.
        text = (document.text or "")[:5000]

        scores = {}

        for category, keywords in self.categories.items():

            score = 0

            for keyword in keywords:

                title_matches = self.count_matches(
                    title, keyword
                )

                text_matches = self.count_matches(
                    text, keyword
                )

                score += (
                    5 * title_matches
                    + text_matches
                )

            scores[category] = score

        best_category = max(
            scores,
            key=scores.get
        )

        if scores[best_category] == 0:
            best_category = "other"

        return {
            "category": best_category,
            "scores": scores
        }