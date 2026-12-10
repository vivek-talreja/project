
from bs4 import BeautifulSoup
from pathlib import Path

from src.processing.document import Document


def load_html(
    file_path,
    doc_id,
    title,
    source_url="",
    year=None,
    authors=None
):
    html_content = Path(file_path).read_text(
        encoding="utf-8"
    )

    soup = BeautifulSoup(html_content, "html.parser")

    # Remove irrelevant elements
    for element in soup(["script", "style", "nav", "footer"]):
        element.decompose()

    # Extract clean text
    full_text = soup.get_text(
        separator="\n",
        strip=True
    )

    return Document(
        doc_id=doc_id,
        title=title,
        text=full_text,
        source="ACL Anthology",
        source_url=source_url,
        year=year,
        authors=authors or [],
        document_type="html",
        metadata={
            "file_path": str(file_path)
        }
    )
