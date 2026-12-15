import time

from src.retrieval.bm25 import BM25
from src.retrieval.semantic_search import SemanticSearch
from src.retrieval.hybrid_search import HybridSearch
from src.retrieval.temporal_search import TemporalSearch
from src.retrieval.query_router import QueryRouter
from src.models.entity_extractor import EntityExtractor
from src.retrieval.multi_step_search import MultiStepSearch

from src.processing.relationship_extractor import (
    RelationshipExtractor
)

from src.retrieval.knowledge_graph import KnowledgeGraph
from src.retrieval.graph_search import GraphSearch


class AdaptiveRetrievalEngine:

    def __init__(self):
        self.entity_extractor = EntityExtractor()

        self.relationship_extractor = RelationshipExtractor()

        self.knowledge_graph = KnowledgeGraph()

        self.router = QueryRouter()

        self.bm25 = BM25()

        self.semantic_search = SemanticSearch()

        self.hybrid_search = HybridSearch(
            self.bm25,
            self.semantic_search
        )
        
        self.multi_step_search = MultiStepSearch(
            self.hybrid_search
        )

        self.temporal_search = TemporalSearch(
            self.hybrid_search
        )
        
        self.graph_search = GraphSearch(
            self.knowledge_graph,
            self.entity_extractor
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
        
        print("\nBuilding knowledge graph...")

        # Reset graph when performing a full fit
        self.knowledge_graph.graph.clear()

        for chunk in documents:

            entities = self.entity_extractor.extract(
                chunk["text"]
            )

            relationships = self.relationship_extractor.extract(
                chunk["text"],
                entities
            )

            self.knowledge_graph.add_entities(
                entities,
                chunk
            )

            self.knowledge_graph.add_relationships(
                relationships,
                chunk
            )

        self.graph_search.fit(documents)

        print(
            "Knowledge graph statistics:",
            self.knowledge_graph.get_statistics()
        )

        self.is_fitted = True

        print("\nAdaptive retrieval engine ready!")

    def add(self, documents):
        if not self.is_fitted:
            return self.fit(documents)
        existing = {d["chunk_id"] for d in self.documents}
        ids = [d["chunk_id"] for d in documents]
        if existing.intersection(ids) or len(set(ids)) != len(ids):
            raise ValueError("Duplicate chunk IDs")
        if not documents:
            return
        extracted = []
        for chunk in documents:
            entities = self.entity_extractor.extract(chunk["text"])
            extracted.append((chunk, entities, self.relationship_extractor.extract(chunk["text"], entities)))
        self.semantic_search.add(documents)
        self.bm25.add(documents)
        for chunk, entities, relationships in extracted:
            self.knowledge_graph.add_entities(entities, chunk)
            self.knowledge_graph.add_relationships(relationships, chunk)
        self.documents = self.documents + list(documents)
        self.graph_search.chunks.update({d["chunk_id"]: d for d in documents})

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
        reasoning_trace = None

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

        elif selected_strategy == "graph":

            results = self.graph_search.search(
                query,
                top_k=top_k
            )

        elif selected_strategy == "multi_step_hybrid":

            reasoning_trace = self.multi_step_search.search(
                query,
                top_k=top_k
            )

            results = reasoning_trace["results"]

            if not reasoning_trace["decomposed"]:

                actual_strategy = "hybrid"

                fallback_reason = (
                    "No supported query decomposition found."
                )

        else:

            raise ValueError(
                f"Unknown retrieval strategy: {selected_strategy}"
            )

        elapsed_time = time.perf_counter() - start_time

        return {
            "query": query,
            "intent": intent,
            "routing": routing,
            "selected_strategy": selected_strategy,
            "actual_strategy": actual_strategy,
            "fallback_reason": fallback_reason,
            "total_results": len(results),
            "latency_ms": elapsed_time * 1000,
            "results": results,
            "reasoning_trace": reasoning_trace
        }