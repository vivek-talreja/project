import re

from sklearn.metrics.pairwise import cosine_similarity


class ClaimExtractor:

    def __init__(
        self,
        embedding_model,
        relevance_threshold=0.30
    ):

        self.embedding_model = embedding_model
        self.relevance_threshold = relevance_threshold

    def split_sentences(self, text):

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text
        )

        return [
            " ".join(sentence.split())
            for sentence in sentences
            if 8 <= len(sentence.split()) <= 100
        ]

    def extract(self, query, evidence, max_claims=4):

        candidates = []
        seen = set()

        for chunk in evidence:

            sentences = self.split_sentences(
                chunk["text"]
            )

            for sentence in sentences:

                normalized = sentence.lower().strip()

                if normalized in seen:
                    continue

                seen.add(normalized)

                candidates.append({
                    "claim": sentence,
                    "doc_id": chunk["doc_id"],
                    "chunk_id": chunk["chunk_id"],
                    "title": chunk.get("title"),
                    "year": chunk.get("year")
                })

        if not candidates:
            return []

        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True
        )

        claim_embeddings = self.embedding_model.encode(
            [item["claim"] for item in candidates],
            convert_to_numpy=True,
            show_progress_bar=False
        )

        similarities = cosine_similarity(
            query_embedding,
            claim_embeddings
        )[0]

        for candidate, similarity in zip(
            candidates,
            similarities
        ):

            candidate["relevance_score"] = float(
                similarity
            )

        candidates = [
            candidate
            for candidate in candidates
            if candidate["relevance_score"]
            >= self.relevance_threshold
        ]

        candidates.sort(
            key=lambda item: item["relevance_score"],
            reverse=True
        )

        return candidates[:max_claims]