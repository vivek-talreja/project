
from src.processing.text_processor import clean_text
from src.processing.chunker import split_into_chunks


def process_document(document, chunk_size=250, overlap=50):

    # Step 1: Clean extracted text
    cleaned_text = clean_text(document.text)

    # Step 2: Generate chunks
    chunks = split_into_chunks(
        text=cleaned_text,
        doc_id=document.doc_id,
        title=document.title,
        year=document.year,
        chunk_size=chunk_size,
        overlap=overlap
    )

    return {
        "doc_id": document.doc_id,
        "title": document.title,
        "year": document.year,
        "cleaned_text": cleaned_text,
        "chunks": chunks,
        "total_chunks": len(chunks)
    }
