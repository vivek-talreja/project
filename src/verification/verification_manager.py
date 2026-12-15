class VerificationManager:

    def __init__(
        self,
        retrieval_engine,
        claim_verifier
    ):

        self.retrieval_engine = retrieval_engine

        self.claim_verifier = claim_verifier

    def verify_claim(
        self,
        claim,
        initial_evidence,
        additional_top_k=5
    ):

        result = self.claim_verifier.verify(
            claim,
            initial_evidence
        )

        result["additional_retrieval"] = False

        result["initial_status"] = result["status"]

        if result["status"] == "insufficient_evidence":

            additional = self.retrieval_engine.search(
                claim,
                top_k=additional_top_k,
                strategy="hybrid"
            )

            combined = {
                chunk["chunk_id"]: chunk
                for chunk in initial_evidence
            }

            for chunk in additional["results"]:

                combined[chunk["chunk_id"]] = chunk

            initial_status = result["status"]

            result = self.claim_verifier.verify(
                claim,
                list(combined.values())
            )

            result["additional_retrieval"] = True

            result["initial_status"] = initial_status

        result["abstain"] = (
            result["status"] == "insufficient_evidence"
        )

        return result