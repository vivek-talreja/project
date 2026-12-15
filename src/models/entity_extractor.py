import re

from transformers import pipeline


class EntityExtractor:

    def __init__(self):

        print("Loading Transformer NER model...")

        self.ner = pipeline(
            "token-classification",
            model="dslim/bert-base-NER",
            aggregation_strategy="simple",
            device=-1
        )

        self.domain_entities = {
            "MODEL": [
                "BERT",
                "DistilBERT",
                "GPT",
                "GPT-2",
                "GPT-3",
                "GPT-4",
                "RoBERTa",
                "T5",
                "MiniLM",
                "Transformer",
                "Transformers",
                "LLaMA",
                "Qwen",
                "Phi-4"
            ],

            "METHOD": [
                "BM25",
                "TF-IDF",
                "RAG",
                "retrieval-augmented generation",
                "semantic search",
                "attention mechanisms",
                "self-attention",
                "fine-tuning",
                "in-context learning",
                "few-shot learning",
                "dense retrieval",
                "natural language inference",
                "reciprocal rank fusion"
            ],

            "METRIC": [
                "accuracy",
                "precision",
                "recall",
                "F1 score",
                "BLEU",
                "ROUGE",
                "BERTScore",
                "cosine similarity",
                "MRR",
                "nDCG"
            ],

            "DATASET": [
                "SQuAD",
                "GLUE",
                "SuperGLUE",
                "MNLI",
                "SNLI",
                "MS MARCO",
                "BEIR"
            ],

            "CONCEPT": [
                "hallucination",
                "factuality",
                "faithfulness",
                "contradiction",
                "entailment",
                "verbosity bias",
                "data contamination",
                "LLM-as-a-judge"
            ]
        }

    def extract(self, text):

        if not text or not text.strip():
            return []

        entities = []

        # Transformer-based extraction
        predictions = self.ner(text)

        for prediction in predictions:

            start = prediction["start"]
            end = prediction["end"]

            entities.append({
                "text": text[start:end],
                "label": prediction["entity_group"],
                "score": float(prediction["score"]),
                "start": start,
                "end": end,
                "method": "transformer"
            })

        # Domain-specific extraction
        for label, terms in self.domain_entities.items():

            for term in terms:

                pattern = (
                    r"\b" + re.escape(term) + r"\b"
                )

                for match in re.finditer(
                    pattern,
                    text,
                    re.IGNORECASE
                ):

                    entities.append({
                        "text": match.group(),
                        "label": label,
                        "score": None,
                        "start": match.start(),
                        "end": match.end(),
                        "method": "domain_rule"
                    })

        # Prefer domain-specific labels and longer spans
        entities.sort(
            key=lambda entity: (
                entity["method"] != "domain_rule",
                -(entity["end"] - entity["start"])
            )
        )

        unique_entities = []

        for entity in entities:

            overlaps = any(
                entity["start"] < existing["end"]
                and entity["end"] > existing["start"]
                for existing in unique_entities
            )

            if not overlaps:
                unique_entities.append(entity)

        return sorted(
            unique_entities,
            key=lambda entity: entity["start"]
        )