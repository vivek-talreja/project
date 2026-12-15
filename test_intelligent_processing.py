from dataclasses import replace

from src.ingestion.ingestion_manager import load_collection

from src.processing.document_classifier import (
    DocumentClassifier
)

from src.processing.duplicate_detector import (
    DuplicateDetector
)


documents = load_collection(
    "data/raw/manifest.json"
)

document_list = list(documents.values())


# =====================================
# TEST 1: Document classification
# =====================================

classifier = DocumentClassifier()

print("\nDOCUMENT CLASSIFICATION")
print("=" * 70)

for document in document_list:

    result = classifier.classify(document)

    document.category = result["category"]

    print("\nDocument:", document.title)

    print("Predicted category:", document.category)

    print("Category scores:", result["scores"])


# =====================================
# TEST 2: Original corpus duplicates
# =====================================

detector = DuplicateDetector(
    threshold=0.8,
    shingle_size=3
)

print("\nORIGINAL CORPUS DUPLICATE DETECTION")
print("=" * 70)

results = detector.detect(document_list)

print("Exact duplicates:", results["exact_duplicates"])

print("Near duplicates:", results["near_duplicates"])


# =====================================
# TEST 3: Controlled duplicate examples
# =====================================

original = max(
    document_list,
    key=lambda doc: len(doc.text or "")
)

# Create an exact copy with a different ID
exact_copy = replace(
    original,
    doc_id="test_exact_duplicate"
)

# Create a modified copy
near_copy = replace(
    original,
    doc_id="test_near_duplicate",
    text=original.text + (
        "\nAdditional discussion about NLP evaluation."
    )
)

test_documents = document_list + [
    exact_copy,
    near_copy
]

print("\nCONTROLLED DUPLICATE TEST")
print("=" * 70)

results = detector.detect(test_documents)

print("\nExact duplicates:")

for duplicate in results["exact_duplicates"]:
    print(duplicate)

print("\nNear duplicates:")

for duplicate in results["near_duplicates"]:
    print(duplicate)


# =====================================
# TEST 4: Assertions
# =====================================

assert any(
    item["document"] == "test_exact_duplicate"
    and item["duplicate_of"] == original.doc_id
    for item in results["exact_duplicates"]
)

assert any(
    item["document"] == "test_near_duplicate"
    and item["duplicate_of"] == original.doc_id
    for item in results["near_duplicates"]
)

print("\nAll controlled duplicate tests passed!")