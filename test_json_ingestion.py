from src.ingestion.json_loader import load_json

document = load_json(
    "data/raw/metadata/sample.json"
)

print("Document:", document.title)
print("ID:", document.doc_id)
print("Year:", document.year)
print("Authors:", document.authors)
print("Category:", document.category)
print("Type:", document.document_type)

print("\nSearchable text:")
print(document.text)

print("\nMetadata:")
print(document.metadata)