import networkx as nx


class KnowledgeGraph:

    def __init__(self):

        self.graph = nx.MultiDiGraph()

    def normalize_entity(self, text):

        normalized = " ".join(
            text.lower().split()
        )

        aliases = {
            "transformers": "transformer",
            "attention mechanisms": "attention mechanism",
            "retrieval-augmented generation": "rag",
            "retrieval augmented generation": "rag"
        }

        return aliases.get(normalized, normalized)

    def add_entities(self, entities, chunk):

        for entity in entities:

            node_id = self.normalize_entity(
                entity["text"]
            )

            if node_id not in self.graph:

                self.graph.add_node(
                    node_id,
                    name=entity["text"],
                    label=entity["label"],
                    chunk_ids=set(),
                    doc_ids=set()
                )

            self.graph.nodes[node_id][
                "chunk_ids"
            ].add(chunk["chunk_id"])

            self.graph.nodes[node_id][
                "doc_ids"
            ].add(chunk["doc_id"])

    def add_relationships(
        self,
        relationships,
        chunk
    ):

        for relationship in relationships:

            subject = self.normalize_entity(
                relationship["subject"]
            )

            obj = self.normalize_entity(
                relationship["object"]
            )

            if subject == obj:
                continue

            self.graph.add_edge(
                subject,
                obj,
                relation=relationship["relation"],
                evidence=relationship["evidence"],
                method=relationship["method"],
                doc_id=chunk["doc_id"],
                chunk_id=chunk["chunk_id"]
            )

    def get_statistics(self):

        return {
            "total_entities": (
                self.graph.number_of_nodes()
            ),

            "total_relationships": (
                self.graph.number_of_edges()
            )
        }

    def get_neighbors(self, entity):

        node_id = self.normalize_entity(entity)

        if node_id not in self.graph:
            return []

        results = []

        for subject, obj, data in (
            self.graph.out_edges(
                node_id,
                data=True
            )
        ):

            results.append({
                "subject": subject,
                "object": obj,
                **data
            })

        for subject, obj, data in (
            self.graph.in_edges(
                node_id,
                data=True
            )
        ):

            results.append({
                "subject": subject,
                "object": obj,
                **data
            })

        return results