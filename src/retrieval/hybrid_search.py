class HybridSearch:

    def __init__(self, bm25, semantic_search, k=60):

        self.bm25 = bm25
        self.semantic_search = semantic_search
        self.k = k

    def search(self, query, top_k=5, candidate_k=10):

        # Ensure enough candidates are retrieved
        candidate_k = max(candidate_k, top_k)

        # Retrieve candidates from both methods
        bm25_results = self.bm25.search(
            query, top_k=candidate_k
        )

        semantic_results = self.semantic_search.search(
            query, top_k=candidate_k
        )

        fused_results = {}

        # Process both ranked lists
        retrieval_results = {
            "bm25": bm25_results,
            "semantic": semantic_results
        }

        for method, results in retrieval_results.items():

            for rank, result in enumerate(results, start=1):

                chunk_id = result["chunk_id"]

                # Initialise the chunk if not already present
                if chunk_id not in fused_results:

                    fused_results[chunk_id] = {
                        **result,
                        "score": 0.0,
                        "bm25_rank": None,
                        "bm25_score": None,
                        "semantic_rank": None,
                        "semantic_score": None
                    }

                # Calculate RRF contribution
                rrf_score = 1 / (self.k + rank)

                fused_results[chunk_id]["score"] += rrf_score

                # Preserve original rank and score
                fused_results[chunk_id][f"{method}_rank"] = rank

                fused_results[chunk_id][f"{method}_score"] = (
                    result["score"]
                )

        # Sort by combined RRF score
        ranked_results = sorted(
            fused_results.values(),
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked_results[:top_k]