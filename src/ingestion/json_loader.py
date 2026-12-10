
import json
from pathlib import Path

from src.processing.document import Document


def load_json(
    file_path,
    doc_id=None
):
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    document_id = doc_id or data.get("doc_id")

    title = data.get("title", "Untitled")
    abstract = data.get("abstract", "")

    # Build searchable text from structured fields
    full_text = f"{title}\n\n{abstract}"

    return Document(
        doc_id=document_id,
        title=title,
        text=full_text,
        source="ACL Anthology",
        source_url=data.get("url", ""),
        year=data.get("year"),
        authors=data.get("authors", []),
        document_type="json",
        category=data.get("category", "unknown"),
        metadata={
            "venue": data.get("venue", ""),
            "keywords": data.get("keywords", []),
            "original_metadata": data
        }
    )
