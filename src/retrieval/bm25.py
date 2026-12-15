
import re
import math
from collections import Counter


class BM25:

    def __init__(self, k1=1.5, b=0.75):

        self.k1 = k1
        self.b = b

        self.documents = []
        self.doc_lengths = []
        self.doc_frequencies = Counter()

        self.avg_doc_length = 0
        self.total_documents = 0

    def tokenize(self, text):
        """
        Convert text into lowercase word tokens.
        """
        return re.findall(r"\b\w+\b", text.lower())

    def fit(self, documents):
        """
        Build the BM25 index from document chunks.
        """

        self.documents = documents

        self.total_documents = len(documents)

        self.doc_lengths = []
        self.doc_frequencies = Counter()

        for document in documents:

            tokens = self.tokenize(document["text"])

            self.doc_lengths.append(len(tokens))

            # Count each term once per document
            unique_terms = set(tokens)

            for term in unique_terms:
                self.doc_frequencies[term] += 1

        if self.total_documents:
            self.avg_doc_length = (
                sum(self.doc_lengths) / self.total_documents
            )
        else:
            self.avg_doc_length = 0

        print("BM25 index created successfully!")
        print("Total chunks:", self.total_documents)
        print("Unique terms:", len(self.doc_frequencies))
        print("Average chunk length:", round(self.avg_doc_length, 2))

    def add(self, documents):
        for document in documents:
            tokens = self.tokenize(document["text"])
            self.doc_lengths.append(len(tokens))
            self.doc_frequencies.update(set(tokens))
        self.documents = self.documents + list(documents)
        self.total_documents = len(self.documents)
        self.avg_doc_length = sum(self.doc_lengths) / max(1, self.total_documents)

    def idf(self, term):
        """
        Calculate inverse document frequency.
        """

        frequency = self.doc_frequencies.get(term, 0)

        return math.log(
            1 + (
                self.total_documents - frequency + 0.5
            ) / (frequency + 0.5)
        )

    def score(self, query, document_index):

        query_terms = set(self.tokenize(query))

        document = self.documents[document_index]

        tokens = self.tokenize(document["text"])

        term_frequencies = Counter(tokens)

        doc_length = self.doc_lengths[document_index]

        score = 0.0

        for term in query_terms:

            frequency = term_frequencies.get(term, 0)

            if frequency == 0:
                continue

            term_idf = self.idf(term)

            numerator = (
                frequency * (self.k1 + 1)
            )

            denominator = frequency + self.k1 * (
                1 - self.b +
                self.b * doc_length / self.avg_doc_length
            )

            score += term_idf * (
                numerator / denominator
            )

        return score

    def search(self, query, top_k=5):

        results = []

        for index, document in enumerate(self.documents):

            relevance_score = self.score(query, index)

            if relevance_score > 0:

                results.append({
                    **document,
                    "score": relevance_score
                })

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:top_k]
