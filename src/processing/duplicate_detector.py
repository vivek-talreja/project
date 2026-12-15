import hashlib
import re


class DuplicateDetector:

    def __init__(
        self,
        threshold=0.8,
        shingle_size=3
    ):

        self.threshold = threshold
        self.shingle_size = shingle_size

    def normalize(self, text):

        text = text.lower()

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def generate_hash(self, text):

        normalized_text = self.normalize(text)

        return hashlib.sha256(
            normalized_text.encode("utf-8")
        ).hexdigest()

    def generate_shingles(self, text):

        tokens = re.findall(
            r"\b\w+\b",
            self.normalize(text)
        )

        n = self.shingle_size

        if len(tokens) < n:
            return set()

        return {
            tuple(tokens[i:i + n])
            for i in range(len(tokens) - n + 1)
        }

    def jaccard_similarity(self, set_a, set_b):

        union = set_a.union(set_b)

        if not union:
            return 0.0

        intersection = set_a.intersection(set_b)

        return len(intersection) / len(union)

    def detect(self, documents):

        hashes = {}
        shingles = {}

        exact_duplicates = []
        near_duplicates = []

        for document in documents:

            doc_id = document.doc_id
            text = document.text or ""

            if not text.strip():
                continue

            fingerprint = self.generate_hash(text)

            # Exact duplicate detection
            if fingerprint in hashes:

                exact_duplicates.append({
                    "document": doc_id,
                    "duplicate_of": hashes[fingerprint],
                    "similarity": 1.0
                })

                continue

            hashes[fingerprint] = doc_id

            # Generate shingles once per document
            current_shingles = self.generate_shingles(
                text
            )

            # Compare with previous unique documents
            for previous_id, previous_shingles in (
                shingles.items()
            ):

                similarity = self.jaccard_similarity(
                    current_shingles,
                    previous_shingles
                )

                if similarity >= self.threshold:

                    near_duplicates.append({
                        "document": doc_id,
                        "duplicate_of": previous_id,
                        "similarity": similarity
                    })

            shingles[doc_id] = current_shingles

        return {
            "exact_duplicates": exact_duplicates,
            "near_duplicates": near_duplicates
        }