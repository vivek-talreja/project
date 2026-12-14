from src.ingestion.ingestion_manager import load_collection
from src.processing.document_processor import process_document

from src.retrieval.bm25 import BM25
from src.retrieval.semantic_search import SemanticSearch
from src.retrieval.hybrid_search import HybridSearch


# Load and process documents
documents = load_collection("data/raw/manifest.json")

all_chunks = []

for document in documents.values():

    result = process_document(document)
    all_chunks.extend(result["chunks"])


# Initialise lexical retrieval
bm25 = BM25()
bm25.fit(all_chunks)


# Initialise semantic retrieval
semantic_search = SemanticSearch()
semantic_search.fit(all_chunks)


# Initialise hybrid retrieval
hybrid_search = HybridSearch(
    bm25=bm25,
    semantic_search=semantic_search,
    k=60
)


queries = [
    "large language models evaluation and benchmarking",
    "How are large language models evaluated?",
    "How can we assess the quality of AI-generated responses?",
    "attention mechanism in transformer models"
]


for query in queries:

    print("\n" + "=" * 80)
    print("QUERY:", query)
    print("=" * 80)

    results = hybrid_search.search(
        query,
        top_k=5,
        candidate_k=5
    )

    for rank, result in enumerate(results, start=1):

        print("\n" + "-" * 60)

        print("Rank:", rank)
        print("Document:", result["title"])
        print("Chunk:", result["chunk_id"])

        print("RRF Score:", round(result["score"], 6))

        print("BM25 Rank:", result["bm25_rank"])
        print("BM25 Score:", result["bm25_score"])

        print("Semantic Rank:", result["semantic_rank"])
        print("Semantic Score:", result["semantic_score"])

        print("\nText preview:")
        print(result["text"][:250])