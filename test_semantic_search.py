
from src.ingestion.ingestion_manager import load_collection
from src.processing.document_processor import process_document
from src.retrieval.semantic_search import SemanticSearch


# Load documents
documents = load_collection(
    "data/raw/manifest.json"
)

# Generate chunks
all_chunks = []

for document in documents.values():

    result = process_document(document)

    all_chunks.extend(result["chunks"])


# Build semantic index
semantic_search = SemanticSearch()

semantic_search.fit(all_chunks)


# Search using natural language
query = "How are large language models evaluated?"

results = semantic_search.search(
    query,
    top_k=5
)


# Display results
print("\nQuery:", query)

for rank, result in enumerate(results, start=1):

    print("\n" + "=" * 60)

    print("Rank:", rank)
    print("Document:", result["title"])
    print("Chunk:", result["chunk_id"])
    print("Similarity:", round(result["score"], 4))

    print("\nText preview:")
    print(result["text"][:400])
