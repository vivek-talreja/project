from src.ingestion.ingestion_manager import load_collection
from src.processing.document_processor import process_document
from src.retrieval.bm25 import BM25
from src.retrieval.semantic_search import SemanticSearch


# Step 1: Load documents
documents = load_collection("data/raw/manifest.json")

all_chunks = []

for document in documents.values():
    result = process_document(document)
    all_chunks.extend(result["chunks"])


# Step 2: Initialise BM25
bm25 = BM25()
bm25.fit(all_chunks)


# Step 3: Initialise semantic search
semantic_search = SemanticSearch()
semantic_search.fit(all_chunks)


# Step 4: Define test queries
queries = [
    "large language models evaluation and benchmarking",
    "How are large language models evaluated?",
    "How can we assess the quality of AI-generated responses?",
    "attention mechanism in transformer models"
]


# Step 5: Compare retrieval results
for query in queries:

    print("\n" + "=" * 80)
    print("QUERY:", query)
    print("=" * 80)

    bm25_results = bm25.search(query, top_k=5)
    semantic_results = semantic_search.search(query, top_k=5)

    print("\nBM25 RESULTS:")

    for rank, result in enumerate(bm25_results, start=1):
        print(
            f"Rank {rank} | "
            f"{result['chunk_id']} | "
            f"Score: {result['score']:.4f}"
        )

    print("\nSEMANTIC RESULTS:")

    for rank, result in enumerate(semantic_results, start=1):
        print(
            f"Rank {rank} | "
            f"{result['chunk_id']} | "
            f"Score: {result['score']:.4f}"
        )

    # Compare overlapping results
    bm25_ids = {
        result["chunk_id"] for result in bm25_results
    }

    semantic_ids = {
        result["chunk_id"] for result in semantic_results
    }

    common_chunks = bm25_ids.intersection(semantic_ids)

    print("\nCommon retrieved chunks:", sorted(common_chunks))
    print("Number of common chunks:", len(common_chunks))