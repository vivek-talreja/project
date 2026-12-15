from collections import defaultdict


class GraphSearch:

    def __init__(
        self,
        knowledge_graph,
        entity_extractor
    ):

        self.knowledge_graph = knowledge_graph
        self.entity_extractor = entity_extractor

        self.chunks = {}

    def fit(self, chunks):

        self.chunks = {
            chunk["chunk_id"]: chunk
            for chunk in chunks
        }

    def search(self, query, top_k=5):

        entities = self.entity_extractor.extract(query)

        graph = self.knowledge_graph.graph

        query_entities = {
            self.knowledge_graph.normalize_entity(
                entity["text"]
            )
            for entity in entities
        }

        matched_entities = {
            entity for entity in query_entities
            if entity in graph
        }

        if not matched_entities:
            return []

        candidates = defaultdict(
            lambda: {
                "entities": set(),
                "explicit": set(),
                "co_occurrence": set(),
                "relationships": []
            }
        )

        # Match query entities to source chunks
        for entity in matched_entities:

            for chunk_id in graph.nodes[entity]["chunk_ids"]:

                candidates[chunk_id]["entities"].add(
                    entity
                )

        # Explore neighboring graph edges
        for entity in matched_entities:

            neighbors = (
                self.knowledge_graph.get_neighbors(entity)
            )

            for relationship in neighbors:

                chunk_id = relationship["chunk_id"]

                subject = relationship["subject"]
                obj = relationship["object"]

                # Score connections between query entities
                if (
                    subject not in matched_entities
                    or obj not in matched_entities
                ):
                    continue

                relation = relationship["relation"]

                if relation == "co_occurs_with":

                    key = tuple(sorted([subject, obj]))

                    candidates[chunk_id][
                        "co_occurrence"
                    ].add(key)

                else:

                    key = (subject, relation, obj)

                    candidates[chunk_id][
                        "explicit"
                    ].add(key)

                if relationship not in candidates[
                    chunk_id
                ]["relationships"]:

                    candidates[chunk_id][
                        "relationships"
                    ].append(relationship)

        results = []

        for chunk_id, candidate in candidates.items():

            if chunk_id not in self.chunks:
                continue

            matched_count = len(candidate["entities"])

            explicit_count = len(candidate["explicit"])

            co_occurrence_count = len(
                candidate["co_occurrence"]
            )

            score = (
                2 * matched_count
                + 3 * explicit_count
                + co_occurrence_count
            )

            results.append({
                **self.chunks[chunk_id],

                "score": float(score),

                "matched_entities": sorted(
                    candidate["entities"]
                ),

                "explicit_relationship_count": (
                    explicit_count
                ),

                "co_occurrence_count": (
                    co_occurrence_count
                ),

                "relationships": (
                    candidate["relationships"]
                )
            })

        results.sort(
            key=lambda result: (
                -result["score"],
                result["chunk_id"]
            )
        )

        return results[:top_k]