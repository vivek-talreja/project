import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class NLIModel:

    def __init__(
        self,
        model_name="cross-encoder/nli-MiniLM2-L6-H768"
    ):

        print("Loading NLI model...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(model_name)
        )

        self.model.eval()

        self.labels = {
            0: "contradiction",
            1: "entailment",
            2: "neutral"
        }

    def predict_batch(
        self,
        premises,
        hypotheses,
        batch_size=8
    ):

        if len(premises) != len(hypotheses):
            raise ValueError(
                "Premises and hypotheses must have equal lengths."
            )

        results = []

        for start in range(
            0, len(premises), batch_size
        ):

            inputs = self.tokenizer(
                premises[start:start + batch_size],
                hypotheses[start:start + batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )

            with torch.inference_mode():

                logits = self.model(**inputs).logits

                probabilities = torch.softmax(
                    logits,
                    dim=-1
                )

            for row in probabilities:

                scores = {
                    self.labels[index]: float(value)
                    for index, value in enumerate(row)
                }

                label = max(
                    scores,
                    key=scores.get
                )

                results.append({
                    "label": label,
                    "confidence": scores[label],
                    "scores": scores
                })

        return results

    def predict(self, premise, hypothesis):

        return self.predict_batch(
            [premise],
            [hypothesis]
        )[0]