from pathlib import Path
from src.ingestion.ingestion_manager import load_collection
from src.processing.document_classifier import DocumentClassifier
from src.processing.duplicate_detector import DuplicateDetector
from src.processing.document_processor import process_document

MANIFEST = "data/raw/corpus_manifest.json"

def prepare_collection(chunk_size=150, overlap=30):
    documents = load_collection(MANIFEST)
    classifier = DocumentClassifier()
    for doc in documents.values():
        doc.category = classifier.classify(doc)["category"]
    duplicates = DuplicateDetector().detect(documents.values())
    for item in duplicates["exact_duplicates"]:
        documents.pop(item["document"], None)
    chunks = [c for doc in documents.values() for c in process_document(doc, chunk_size, overlap)["chunks"]]
    return documents, chunks, duplicates
