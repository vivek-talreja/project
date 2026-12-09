
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Document:

    doc_id: str
    title: str
    text: str

    source: str
    source_url: str

    year: Optional[int] = None
    authors: list[str] = field(default_factory=list)

    document_type: str = "research_paper"
    category: str = "unknown"

    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "source": self.source,
            "source_url": self.source_url,
            "year": self.year,
            "authors": self.authors,
            "document_type": self.document_type,
            "category": self.category,
            "metadata": self.metadata
        }
