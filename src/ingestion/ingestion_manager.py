
import json
from pathlib import Path

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.html_loader import load_html
from src.ingestion.json_loader import load_json


def load_collection(manifest_path):
    manifest_path = Path(manifest_path)

    with open(manifest_path, "r", encoding="utf-8") as file:
        entries = json.load(file)

    project_root = manifest_path.resolve().parents[2]

    documents = {}

    for entry in entries:
        doc_id = entry["doc_id"]

        title = entry.get("title", "Untitled")
        year = entry.get("year")
        authors = entry.get("authors", [])

        representations = []
        loaded_documents = []

        # Load PDF
        if entry.get("pdf"):
            pdf_path = project_root / entry["pdf"]

            if pdf_path.exists():
                doc = load_pdf(
                    pdf_path,
                    doc_id,
                    title,
                    year=year,
                    authors=authors
                )
                loaded_documents.append(doc)
                representations.append("pdf")

        # Load HTML
        if entry.get("html"):
            html_path = project_root / entry["html"]

            if html_path.exists():
                doc = load_html(
                    html_path,
                    doc_id,
                    title,
                    year=year,
                    authors=authors
                )
                loaded_documents.append(doc)
                representations.append("html")

        # Load JSON metadata
        json_metadata = {}

        if entry.get("json"):
            json_path = project_root / entry["json"]

            if json_path.exists():
                metadata_doc = load_json(
                    json_path,
                    doc_id=doc_id
                )

                json_metadata = metadata_doc.metadata[
                    "original_metadata"
                ]

                loaded_documents.append(metadata_doc)
                representations.append("json")

        if not loaded_documents:
            print(f"Skipping {doc_id}: no valid files found")
            continue

        # Prefer PDF, then HTML, then JSON abstract
        priority = {"pdf": 0, "html": 1, "json": 2}

        selected_doc = min(
            loaded_documents,
            key=lambda d: priority[d.document_type]
        )

        # Merge metadata
        selected_doc.source_url = entry.get("url") or json_metadata.get("url") or selected_doc.source_url
        selected_doc.title = json_metadata.get("title", title)
        selected_doc.year = json_metadata.get("year", year)
        selected_doc.authors = json_metadata.get("authors", authors)

        selected_doc.category = json_metadata.get(
            "category", "unknown"
        )

        selected_doc.metadata.update({
            "venue": json_metadata.get("venue", ""),
            "keywords": json_metadata.get("keywords", []),
            "representations": representations,
            "representation_count": len(representations),
            "license_url": entry.get("license_url", "")
        })

        documents[doc_id] = selected_doc

    return documents
