class ContradictionDetector:

    def __init__(
        self,
        nli_model,
        threshold=0.8
    ):

        self.nli_model = nli_model

        self.threshold = threshold

        self.context_fields = [
            "entity",
            "dataset",
            "metric",
            "reporting_period",
            "experimental_setting",
            "scope",
            "definition"
        ]

    def compare(self, first, second):

        prediction = self.nli_model.predict(
            first["claim"],
            second["claim"]
        )

        differences = []

        missing_context = []

        for field in self.context_fields:

            first_value = first.get(field)
            second_value = second.get(field)

            if first_value is None or second_value is None:

                missing_context.append(field)

                continue

            if (
                str(first_value).strip().lower()
                != str(second_value).strip().lower()
            ):

                differences.append({
                    "field": field,
                    "first": first_value,
                    "second": second_value
                })

        if (
            prediction["label"] != "contradiction"
            or prediction["confidence"] < self.threshold
        ):

            status = "no_detected_contradiction"

        elif differences:

            status = "possible_contextual_difference"

        elif missing_context:

            status = "contradiction_requires_review"

        else:

            status = "potential_genuine_contradiction"

        return {
            "first_claim": first["claim"],
            "second_claim": second["claim"],
            "status": status,
            "nli_prediction": prediction,
            "context_differences": differences,
            "missing_context": missing_context
        }