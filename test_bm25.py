
from src.ingestion.ingestion_manager import load_collection
from src.processing.document_processor import process_document
from src.retrieval.bm25 import BM25


# 1. Load documents
documents = load_collection(
    "data/raw/manifest.json"
)


# 2. Process documents and collect chunks
all_chunks = []

for document in documents.values():

    result = process_document(document)

    all_chunks.extend(result["chunks"])


# 3. Build BM25 index
bm25 = BM25()

bm25.fit(all_chunks)


# 4. Search
query = "large language models evaluation and benchmarking"

results = bm25.search(query, top_k=5)


# 5. Display results
print("\nQuery:", query)

print("\nTop search results:")

for rank, result in enumerate(results, start=1):

    print("\n" + "=" * 60)

    print("Rank:", rank)
    print("Document:", result["title"])
    print("Chunk ID:", result["chunk_id"])
    print("Score:", round(result["score"], 4))

    print("\nText preview:")
    print(result["text"][:400])
