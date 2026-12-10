
import pymupdf

from src.processing.document import Document


def load_pdf(
    file_path,
    doc_id,
    title,
    source_url="",
    year=None,
    authors=None
):

    pdf = pymupdf.open(file_path)

    pages = []

    for page_number, page in enumerate(pdf):

        text = page.get_text("text")

        pages.append({
            "page": page_number + 1,
            "text": text
        })

    full_text = "\n".join(
        page["text"] for page in pages
    )

    pdf.close()

    return Document(
        doc_id=doc_id,
        title=title,
        text=full_text,
        source="ACL Anthology",
        source_url=source_url,
        year=year,
        authors=authors or [],
        document_type="pdf",
        metadata={
            "file_path": str(file_path),
            "pages": pages
        }
    )
