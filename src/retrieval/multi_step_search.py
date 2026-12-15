from src.reasoning.query_decomposer import QueryDecomposer


class MultiStepSearch:

    def __init__(self, hybrid_search):

        self.hybrid_search = hybrid_search

        self.decomposer = QueryDecomposer()

    def search(self, query, top_k=5):

        subqueries = self.decomposer.decompose(query)

        evidence = {}
        steps = []

        for step_number, subquery in enumerate(
            subqueries, start=1
        ):

            results = self.hybrid_search.search(
                subquery,
                top_k=top_k
            )

            steps.append({
                "step": step_number,
                "subquery": subquery,
                "retrieved_chunks": len(results),
                "chunk_ids": [
                    result["chunk_id"]
                    for result in results
                ]
            })

            for rank, result in enumerate(
                results, start=1
            ):

                chunk_id = result["chunk_id"]

                if chunk_id not in evidence:

                    evidence[chunk_id] = {
                        **result,
                        "score": 0.0,
                        "matched_subqueries": [],
                        "step_ranks": {}
                    }

                evidence[chunk_id]["score"] += (
                    1 / (60 + rank)
                )

                evidence[chunk_id][
                    "matched_subqueries"
                ].append(subquery)

                evidence[chunk_id]["step_ranks"][
                    step_number
                ] = rank

        ranked_results = sorted(
            evidence.values(),
            key=lambda result: (
                -result["score"],
                result["chunk_id"]
            )
        )

        # Preserve evidence from each subquery
        selected = {}

        for step in steps:

            if len(selected) >= top_k:
                break

            for chunk_id in step["chunk_ids"]:

                if chunk_id not in selected:

                    selected[chunk_id] = evidence[
                        chunk_id
                    ]

                    break

        # Fill remaining positions using combined ranking
        for result in ranked_results:

            if len(selected) >= top_k:
                break

            selected[result["chunk_id"]] = result

        final_results = sorted(
            selected.values(),
            key=lambda result: (
                -result["score"],
                result["chunk_id"]
            )
        )

        return {
            "query": query,
            "subqueries": subqueries,
            "decomposed": len(subqueries) > 1,
            "steps": steps,
            "unique_documents": len({
                result["doc_id"]
                for result in final_results
            }),
            "results": final_results
        }