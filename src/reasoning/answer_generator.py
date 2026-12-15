class AnswerGenerator:

    def generate(
        self,
        query,
        verified_claims,
        reasoning_trace=None
    ):

        answer = {
            "query": query,
            "supported_facts": [],
            "conflicting_evidence": [],
            "contradicted_claims": [],
            "inferences": [],
            "missing_information": [],
            "uncertainty": [],
            "reasoning_trace": reasoning_trace,
            "abstained": False
        }

        for result in verified_claims:

            status = result["status"]

            if status == "supported":

                answer["supported_facts"].append({
                    "claim": result["claim"],
                    "citations": result[
                        "supporting_evidence"
                    ]
                })

            elif status == "conflicting_evidence":

                answer["conflicting_evidence"].append({
                    "claim": result["claim"],
                    "supporting": result[
                        "supporting_evidence"
                    ],
                    "contradicting": result[
                        "contradicting_evidence"
                    ],
                    "note": (
                        "Potential conflict. "
                        "Contextual review is required."
                    )
                })

            elif status == "contradicted":

                answer["contradicted_claims"].append({
                    "claim": result["claim"],
                    "citations": result[
                        "contradicting_evidence"
                    ]
                })

            else:

                answer["missing_information"].append({
                    "claim": result["claim"],
                    "reason": (
                        "Insufficient supporting evidence."
                    )
                })

        if not verified_claims:

            answer["missing_information"].append({
                "claim": query,
                "reason": (
                    "No sufficiently relevant candidate "
                    "statements were retrieved."
                )
            })

        if reasoning_trace:

            unique_documents = reasoning_trace.get(
                "unique_documents", 0
            )

            if unique_documents < 2:

                answer["uncertainty"].append(
                    "Multiple independent documents "
                    "were not retrieved."
                )

            answer["uncertainty"].append(
                "Retrieved subquery evidence does not "
                "guarantee that every part of the "
                "comparison has been answered."
            )

        if not answer["supported_facts"]:

            answer["abstained"] = True

            answer["uncertainty"].append(
                "The system cannot provide a sufficiently "
                "supported answer from the available corpus."
            )

        answer["uncertainty"].append(
            "NLI predictions indicate textual support, "
            "not independently established scientific truth."
        )

        return answer