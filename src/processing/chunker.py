
def split_into_chunks(
    text,
    doc_id,
    title,
    year=None,
    chunk_size=250,
    overlap=50
):
    """
    Split a document into overlapping word-based chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and smaller than chunk_size"
        )

    # Split into paragraphs
    paragraphs = [
        p.strip()
        for p in text.split("\n")
        if p.strip()
    ]

    # Combine paragraphs into word sequences
    words = []

    for paragraph in paragraphs:
        words.extend(paragraph.split())

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = start + chunk_size

        chunk_words = words[start:end]

        if not chunk_words:
            break

        chunk_text = " ".join(chunk_words)

        chunks.append({
            "chunk_id": f"{doc_id}_chunk_{len(chunks)}",
            "doc_id": doc_id,
            "title": title,
            "year": year,
            "chunk_index": len(chunks),
            "start_word": start,
            "end_word": min(end, len(words)),
            "text": chunk_text
        })

        if end >= len(words):
            break

    return chunks
