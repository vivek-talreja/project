from src.ingestion.ingestion_manager import load_collection
from src.processing.document_processor import process_document

from src.models.entity_extractor import EntityExtractor

from src.processing.relationship_extractor import (
    RelationshipExtractor
)

from src.retrieval.knowledge_graph import KnowledgeGraph
from src.retrieval.graph_search import GraphSearch



entity_extractor = EntityExtractor()

relationship_extractor = RelationshipExtractor()

knowledge_graph = KnowledgeGraph()

graph_search = GraphSearch(
    knowledge_graph,
    entity_extractor
)



# =====================================
# TEST 1: Controlled example
# =====================================

text = (
    "BERT was introduced by Google. "
    "The Transformer uses attention mechanisms. "
    "BERT was evaluated on GLUE. "
    "RAG uses dense retrieval."
)

print("\nCONTROLLED ENTITY EXTRACTION")
print("=" * 70)

entities = entity_extractor.extract(text)

for entity in entities:

    print(
        entity["text"],
        "|",
        entity["label"],
        "|",
        entity["method"]
    )


print("\nCONTROLLED RELATIONSHIP EXTRACTION")
print("=" * 70)

relationships = relationship_extractor.extract(
    text,
    entities
)

for relationship in relationships:

    print(
        relationship["subject"],
        "--",
        relationship["relation"],
        "-->",
        relationship["object"]
    )

    print("Evidence:", relationship["evidence"])


# =====================================
# TEST 2: Real corpus
# =====================================

documents = load_collection(
    "data/raw/manifest.json"
)

all_chunks = []

for document in documents.values():

    result = process_document(document)

    all_chunks.extend(result["chunks"])


print("\nBUILDING KNOWLEDGE GRAPH")
print("=" * 70)

for index, chunk in enumerate(all_chunks, start=1):

    entities = entity_extractor.extract(
        chunk["text"]
    )

    relationships = relationship_extractor.extract(
        chunk["text"],
        entities
    )

    knowledge_graph.add_entities(
        entities,
        chunk
    )

    knowledge_graph.add_relationships(
        relationships,
        chunk
    )

    print(
        f"Chunk {index}/{len(all_chunks)} | "
        f"Entities: {len(entities)} | "
        f"Relationships: {len(relationships)}"
    )


# =====================================
# TEST 3: Graph statistics
# =====================================

print("\nKNOWLEDGE GRAPH STATISTICS")
print("=" * 70)

print(knowledge_graph.get_statistics())


# =====================================
# TEST 4: Graph exploration
# =====================================

for entity in [
    "BERT",
    "Transformer",
    "attention mechanism",
    "Google"
]:

    print("\n" + "=" * 70)

    print("Entity:", entity)

    neighbors = knowledge_graph.get_neighbors(
        entity
    )

    print("Relationships found:", len(neighbors))

    for relationship in neighbors[:5]:

        print(
            relationship["subject"],
            "--",
            relationship["relation"],
            "-->",
            relationship["object"]
        )

        print(
            "Source:",
            relationship["chunk_id"]
        )

        print(
            "Evidence:",
            relationship["evidence"][:200]
        )
        

graph_search.fit(all_chunks)


queries = [
    "What is the relationship between BERT and Transformers?",
    "How are Transformers related to attention mechanisms?",
    "What is the relationship between Google and Mistral?",
    "What is the relationship between BERT and GLUE?",
    "What is the relationship between photosynthesis and chlorophyll?"
]


print("\nGRAPH RETRIEVAL TEST")
print("=" * 70)


for query in queries:

    print("\n" + "=" * 70)
    print("Query:", query)

    results = graph_search.search(
        query,
        top_k=3
    )

    print("Retrieved chunks:", len(results))

    if not results:

        print("No matching graph evidence found.")
        continue

    for rank, result in enumerate(results, start=1):

        print("\nRank:", rank)

        print("Document:", result["title"])

        print("Chunk:", result["chunk_id"])

        print("Graph score:", result["score"])

        print(
            "Matched entities:",
            result["matched_entities"]
        )

        print(
            "Explicit relationships:",
            result["explicit_relationship_count"]
        )

        print(
            "Co-occurrence connections:",
            result["co_occurrence_count"]
        )

        for relationship in result["relationships"][:3]:

            print(
                relationship["subject"],
                "--",
                relationship["relation"],
                "-->",
                relationship["object"]
            )

            print(
                "Evidence:",
                relationship["evidence"][:200]
            )