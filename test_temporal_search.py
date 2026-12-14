from src.ingestion.ingestion_manager import load_collection
from src.processing.document_processor import process_document

from src.retrieval.bm25 import BM25
from src.retrieval.semantic_search import SemanticSearch
from src.retrieval.hybrid_search import HybridSearch
from src.retrieval.temporal_search import TemporalSearch


# Load documents
documents = load_collection("data/raw/manifest.json")

all_chunks = []

for document in documents.values():

    result = process_document(document)
    all_chunks.extend(result["chunks"])


# Initialise retrieval engines
bm25 = BM25()
bm25.fit(all_chunks)

semantic_search = SemanticSearch()
semantic_search.fit(all_chunks)

hybrid_search = HybridSearch(
    bm25,
    semantic_search
)

temporal_search = TemporalSearch(hybrid_search)


# Inspect available document years
print("\nDOCUMENT METADATA")

for document in documents.values():

    print(
        document.doc_id,
        "|",
        document.title,
        "| Year:",
        document.year
    )


# Test queries
queries = [
    "Find language model papers published after 2020",
    "Find Transformer papers published before 2020",
    "Find attention mechanism papers published in 2017",
    "Find NLP papers published between 2017 and 2024",
    "Find papers published after 2027"
]


for query in queries:

    print("\n" + "=" * 70)

    print("Query:", query)

    constraint = temporal_search.extract_constraint(query)

    print("Temporal constraint:", constraint)

    results = temporal_search.search(
        query,
        top_k=5
    )

    print("Retrieved chunks:", len(results))

    if not results:

        print("No evidence matching the temporal constraint.")
        continue

    for rank, result in enumerate(results, start=1):

        print("\nRank:", rank)
        print("Document:", result["title"])
        print("Chunk:", result["chunk_id"])
        print("Year:", result["year"])
        print("RRF Score:", round(result["score"], 6))

        print(
            "Constraint satisfied:",
            temporal_search.matches_constraint(
                result["year"],
                constraint
            )
        )