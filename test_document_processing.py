
from src.ingestion.ingestion_manager import load_collection
from src.processing.document_processor import process_document

# Load documents
documents = load_collection(
    "data/raw/manifest.json"
)

# Process each document
for doc_id, document in documents.items():

    result = process_document(
        document,
        chunk_size=250,
        overlap=50
    )

    print("\n" + "=" * 60)

    print("Document:", result["title"])
    print("Document ID:", result["doc_id"])
    print("Total words:", len(result["cleaned_text"].split()))
    print("Total chunks:", result["total_chunks"])

    print("\nFirst chunk:")
    print(result["chunks"][0]["text"][:500])

    print("\nFirst chunk metadata:")
    print({
        key: value
        for key, value in result["chunks"][0].items()
        if key != "text"
    })
