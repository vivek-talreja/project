import time
from src.reasoning.evidence_synthesis import enrich_answer

from src.retrieval.adaptive_engine import (
    AdaptiveRetrievalEngine
)

from src.models.nli_model import NLIModel

from src.reasoning.claim_extractor import (
    ClaimExtractor
)

from src.reasoning.answer_generator import (
    AnswerGenerator
)

from src.verification.claim_verifier import (
    ClaimVerifier
)

from src.verification.verification_manager import (
    VerificationManager
)


class ScholarLens:

    def __init__(self):

        self.retrieval_engine = (
            AdaptiveRetrievalEngine()
        )

        self.nli_model = NLIModel()

        self.claim_extractor = ClaimExtractor(
            self.retrieval_engine.semantic_search.model
        )

        self.claim_verifier = ClaimVerifier(
            self.nli_model
        )

        self.verification_manager = VerificationManager(
            self.retrieval_engine,
            self.claim_verifier
        )

        self.answer_generator = AnswerGenerator()

    def fit(self, chunks):

        self.retrieval_engine.fit(chunks)

    def investigate(
        self,
        query,
        top_k=5,
        strategy="auto",
        max_claims=4
    ):

        start_time = time.perf_counter()

        # Step 1: Adaptive retrieval
        retrieval = self.retrieval_engine.search(
            query,
            top_k=top_k,
            strategy=strategy
        )

        evidence = retrieval["results"]

        # Step 2: Candidate claim extraction
        candidates = self.claim_extractor.extract(
            query,
            evidence,
            max_claims=max_claims
        )

        # Step 3: Independent claim verification
        verified_claims = []

        for candidate in candidates:

            claim = candidate["claim"]

            result = (
                self.verification_manager.verify_claim(
                    claim,
                    evidence,
                    additional_top_k=top_k + 3
                )
            )

            result["candidate_source"] = candidate

            verified_claims.append(result)

        # Step 4: Structured answer generation
        answer = self.answer_generator.generate(
            query,
            verified_claims,
            reasoning_trace=retrieval.get(
                "reasoning_trace"
            )
        )

        enrich_answer(answer, verified_claims, evidence, retrieval.get("reasoning_trace"), self.nli_model)

        elapsed_time = (
            time.perf_counter() - start_time
        )

        return {
            "query": query,
            "intent": retrieval["intent"],
            "selected_strategy": retrieval[
                "selected_strategy"
            ],
            "actual_strategy": retrieval[
                "actual_strategy"
            ],
            "retrieval_latency_ms": retrieval[
                "latency_ms"
            ],
            "total_latency_ms": elapsed_time * 1000,
            "retrieved_evidence": evidence,
            "candidate_claims": candidates,
            "verified_claims": verified_claims,
            "answer": answer
        }