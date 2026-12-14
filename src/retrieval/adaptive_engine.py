import time

from src.retrieval.bm25 import BM25
from src.retrieval.semantic_search import SemanticSearch
from src.retrieval.hybrid_search import HybridSearch
from src.retrieval.temporal_search import TemporalSearch
from src.retrieval.query_router import QueryRouter


class AdaptiveRetrievalEngine:

    def __init__(self):

        self.router = QueryRouter()

        self.bm25 = BM25()

        self.semantic_search = SemanticSearch()

        self.hybrid_search = HybridSearch(
            self.bm25,
            self.semantic_search
        )

        self.temporal_search = TemporalSearch(
            self.hybrid_search
        )

        self.documents = []
        self.is_fitted = False

    def fit(self, documents):

        if not documents:
            raise ValueError("No document chunks provided.")

        self.is_fitted = False
        self.documents = documents

        self.bm25.fit(documents)

        self.semantic_search.fit(documents)

        self.is_fitted = True

        print("\nAdaptive retrieval engine ready!")

    def search(self, query, top_k=5, strategy="auto"):

        if not self.is_fitted:
            raise RuntimeError("Fit the engine before searching.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        start_time = time.perf_counter()

        # Determine query intent
        routing = self.router.route(query)

        intent = routing["intent"]

        # Automatic or manually selected strategy
        if strategy == "auto":
            selected_strategy = routing["strategy"]
        else:
            selected_strategy = strategy

        actual_strategy = selected_strategy
        fallback_reason = None

        # Execute retrieval
        if selected_strategy == "bm25":

            results = self.bm25.search(
                query, top_k=top_k
            )

        elif selected_strategy == "semantic":

            results = self.semantic_search.search(
                query, top_k=top_k
            )

        elif selected_strategy == "hybrid":

            results = self.hybrid_search.search(
                query, top_k=top_k
            )

        elif selected_strategy == "temporal_hybrid":

            results = self.temporal_search.search(
                query, top_k=top_k
            )

        elif selected_strategy in [
            "graph",
            "multi_step_hybrid"
        ]:

            # Temporary fallback until implemented
            actual_strategy = "hybrid"

            fallback_reason = (
                f"{selected_strategy} is not implemented yet."
            )

            results = self.hybrid_search.search(
                query, top_k=top_k
            )

        else:

            raise ValueError(
                f"Unknown retrieval strategy: {selected_strategy}"
            )

        elapsed_time = time.perf_counter() - start_time

        return {
            "query": query,
            "intent": intent,
            "selected_strategy": selected_strategy,
            "actual_strategy": actual_strategy,
            "fallback_reason": fallback_reason,
            "total_results": len(results),
            "latency_ms": elapsed_time * 1000,
            "results": results
        }