from src.ingestion.html_loader import load_html

document = load_html(
    file_path="data/raw/html/sample.html",
    doc_id="paper_002",
    title="Transformer Models in NLP",
    source_url="https://example.com"
)

print("Document:", document.title)
print("Type:", document.document_type)
print("Characters:", len(document.text))
print("\nExtracted text:")
print(document.text)