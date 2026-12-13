
from src.ingestion.ingestion_manager import load_collection

documents = load_collection(
    "data/raw/manifest.json"
)

print("Total unique documents:", len(documents))

for doc_id, document in documents.items():

    print("\n" + "=" * 50)

    print("Document ID:", doc_id)
    print("Title:", document.title)
    print("Year:", document.year)
    print("Authors:", document.authors)
    print("Primary format:", document.document_type)

    print(
        "Available representations:",
        document.metadata["representations"]
    )

    print("Text length:", len(document.text))

    print("\nText preview:")
    print(document.text[:300])
