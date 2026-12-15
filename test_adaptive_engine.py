from src.ingestion.ingestion_manager import load_collection
from src.processing.document_processor import process_document

from src.retrieval.adaptive_engine import (
    AdaptiveRetrievalEngine
)


# Load and process documents
documents = load_collection("data/raw/manifest.json")

all_chunks = []

for document in documents.values():

    result = process_document(document)

    all_chunks.extend(result["chunks"])


# Initialise the engine
engine = AdaptiveRetrievalEngine()

engine.fit(all_chunks)


# Test automatic retrieval
queries = [
    "attention mechanism",
    "How are large language models evaluated?",
    "large language models evaluation and benchmarking",
    "Find Transformer papers published before 2020",
    "What is the relationship between BERT and Transformers?",
    "Compare BERT and GPT in terms of architecture",
    "Find papers published after 2027"
]


for query in queries:

    response = engine.search(
        query,
        top_k=3
    )

    print("\n" + "=" * 70)

    print("Query:", response["query"])
    print("Intent:", response["intent"])

    print(
        "Selected strategy:",
        response["selected_strategy"]
    )

    print(
        "Actual strategy:",
        response["actual_strategy"]
    )

    print(
        "Latency:",
        round(response["latency_ms"], 2),
        "ms"
    )

    print("Total results:", response["total_results"])

    if response["fallback_reason"]:

        print(
            "Fallback:",
            response["fallback_reason"]
        )

    if not response["results"]:

        print("No matching evidence found.")
        continue

    for rank, result in enumerate(
        response["results"], start=1
    ):

        print("\nRank:", rank)
        print("Document:", result["title"])
        print("Chunk:", result["chunk_id"])
        print("Year:", result.get("year"))
        print("Score:", round(result["score"], 6))


# Test manual strategy selection
query = "How are large language models evaluated?"

print("\n" + "=" * 70)
print("MANUAL RETRIEVAL COMPARISON")
print("Query:", query)

for strategy in ["bm25", "semantic", "hybrid"]:

    response = engine.search(
        query,
        top_k=3,
        strategy=strategy
    )

    print("\nStrategy:", response["actual_strategy"])

    print(
        "Latency:",
        round(response["latency_ms"], 2),
        "ms"
    )

    for rank, result in enumerate(
        response["results"], start=1
    ):

        print(
            f"Rank {rank} | "
            f"{result['chunk_id']} | "
            f"Score: {result['score']:.6f}"
        )
        
print("\n" + "=" * 70)
print("MULTI-STEP RETRIEVAL TEST")

queries = [
    "Compare BERT and GPT in terms of architecture",
    "Compare BM25 and dense retrieval in terms of performance",
    "Compare RAG and fine-tuning"
]

for query in queries:

    response = engine.search(
        query,
        top_k=5
    )

    print("\nQuery:", query)

    print(
        "Selected strategy:",
        response["selected_strategy"]
    )

    print(
        "Actual strategy:",
        response["actual_strategy"]
    )

    trace = response["reasoning_trace"]

    if trace is None:
        print("No reasoning trace available.")
        continue

    print("Subqueries:", trace["subqueries"])

    print(
        "Unique documents:",
        trace["unique_documents"]
    )

    print("\nIntermediate retrieval steps:")

    for step in trace["steps"]:

        print(step)

    print("\nCombined evidence:")

    for result in response["results"]:

        print(
            result["chunk_id"],
            "|",
            result["matched_subqueries"],
            "|",
            round(result["score"], 6)
        )