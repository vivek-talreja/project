
from src.ingestion.pdf_loader import load_pdf


document = load_pdf(
    file_path="data/raw/pdf/sample.pdf",
    doc_id="paper_001",
    title="Sample Research Paper",
    source_url="https://aclanthology.org/"
)

print("Document:", document.title)
print("Characters:", len(document.text))
print("Pages:", len(document.metadata["pages"]))

print("\nFirst 500 characters:")
print(document.text[:500])
