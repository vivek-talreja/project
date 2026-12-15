
import re
from src.processing.text_processor import clean_text
from src.processing.chunker import split_into_chunks


def process_document(document, chunk_size=250, overlap=50):

    # Step 1: Clean extracted text
    text = document.text
    if document.document_type == "pdf":
        # Remove trailing bibliography when a standalone heading is detected.
        match = re.search(r"(?im)^\s*(references|bibliography)\s*$", text)
        if match and match.start() > len(text) * 0.35:
            text = text[:match.start()]
    cleaned_text = clean_text(text)

    # Step 2: Generate chunks
    chunks = split_into_chunks(
        text=cleaned_text,
        doc_id=document.doc_id,
        title=document.title,
        year=document.year,
        chunk_size=chunk_size,
        overlap=overlap
    )

    for chunk in chunks:
        chunk.update(source_url=document.source_url, category=document.category, document_type=document.document_type)

    return {
        "doc_id": document.doc_id,
        "title": document.title,
        "year": document.year,
        "cleaned_text": cleaned_text,
        "chunks": chunks,
        "total_chunks": len(chunks)
    }
