import re


class ClaimVerifier:

    def __init__(
        self,
        nli_model,
        entailment_threshold=0.8,
        contradiction_threshold=0.8
    ):

        self.nli_model = nli_model

        self.entailment_threshold = (
            entailment_threshold
        )

        self.contradiction_threshold = (
            contradiction_threshold
        )

    def normalize(self, text):

        return " ".join(
            text.lower().split()
        )

    def tokenize(self, text):

        return set(
            re.findall(
                r"\b\w+\b",
                text.lower()
            )
        )

    def split_sentences(self, text):

        return [
            " ".join(sentence.split())
            for sentence in re.split(
                r"(?<=[.!?])\s+",
                text
            )
            if sentence.strip()
        ]

    def select_sentences(
        self,
        claim,
        text,
        top_k=2
    ):

        claim_tokens = self.tokenize(claim)

        sentences = self.split_sentences(text)

        ranked = []

        for sentence in sentences:

            sentence_tokens = self.tokenize(
                sentence
            )

            overlap = len(
                claim_tokens & sentence_tokens
            )

            score = overlap / max(
                len(claim_tokens), 1
            )

            if score >= 0.2:

                ranked.append(
                    (sentence, score)
                )

        ranked.sort(
            key=lambda item: item[1],
            reverse=True
        )

        return [
            sentence
            for sentence, score in ranked[:top_k]
        ]

    def verify(self, claim, evidence):

        supporting = []
        contradicting = []
        uncertain = []

        candidates = []

        seen = set()

        normalized_claim = self.normalize(claim)

        for chunk in evidence:

            text = chunk.get("text", "")

            if not text.strip():
                continue

            sentences = self.select_sentences(
                claim,
                text
            )

            for sentence in sentences:

                key = (
                    chunk["doc_id"],
                    self.normalize(sentence)
                )

                if key in seen:
                    continue

                seen.add(key)

                record = {
                    "doc_id": chunk["doc_id"],
                    "chunk_id": chunk["chunk_id"],
                    "title": chunk.get("title"),
                    "year": chunk.get("year"),
                    "text": sentence
                }

                # Deterministic source grounding
                if (
                    self.normalize(sentence)
                    == normalized_claim
                ):

                    supporting.append({
                        **record,
                        "nli_label": None,
                        "confidence": None,
                        "scores": None,
                        "verification_method":
                            "exact_source_match"
                    })

                else:

                    candidates.append(record)

        predictions = self.nli_model.predict_batch(
            [
                item["text"]
                for item in candidates
            ],
            [claim] * len(candidates)
        )

        for record, prediction in zip(
            candidates,
            predictions
        ):

            record.update({
                "nli_label": prediction["label"],
                "confidence": prediction["confidence"],
                "scores": prediction["scores"],
                "verification_method": "nli"
            })

            if (
                prediction["label"] == "entailment"
                and prediction["confidence"]
                >= self.entailment_threshold
            ):

                supporting.append(record)

            elif (
                prediction["label"] == "contradiction"
                and prediction["confidence"]
                >= self.contradiction_threshold
            ):

                contradicting.append(record)

            else:

                uncertain.append(record)

        if supporting and contradicting:

            status = "conflicting_evidence"

        elif supporting:

            status = "supported"

        elif contradicting:

            status = "contradicted"

        else:

            status = "insufficient_evidence"

        supporting_documents = {
            item["doc_id"]
            for item in supporting
        }

        return {
            "claim": claim,
            "status": status,
            "supporting_evidence": supporting,
            "contradicting_evidence": contradicting,
            "uncertain_evidence": uncertain,
            "evidence_checked": len(evidence),
            "supporting_document_count": len(
                supporting_documents
            ),
            "cross_document_support": (
                len(supporting_documents) >= 2
            )
        }