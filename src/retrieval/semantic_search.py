
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class SemanticSearch:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):

        print("Loading embedding model...")

        self.model = SentenceTransformer(model_name)

        self.documents = []
        self.embeddings = None

    def fit(self, documents):

        self.documents = documents

        texts = [
            document["text"]
            for document in documents
        ]

        print("Generating document embeddings...")

        self.embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        print("Embeddings generated:", self.embeddings.shape)

    def add(self, documents):
        if not documents:
            return
        new_embeddings = self.model.encode([d["text"] for d in documents], convert_to_numpy=True)
        self.embeddings = np.concatenate([self.embeddings, new_embeddings], axis=0)
        self.documents = self.documents + list(documents)

    def search(self, query, top_k=5):

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        )

        similarities = cosine_similarity(
            query_embedding,
            self.embeddings
        )[0]

        ranked_indices = similarities.argsort()[::-1]

        results = []

        for index in ranked_indices[:top_k]:

            results.append({
                **self.documents[index],
                "score": float(similarities[index])
            })

        return results
