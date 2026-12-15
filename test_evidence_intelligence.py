from src.models.nli_model import NLIModel

from src.verification.claim_verifier import (
    ClaimVerifier
)

from src.reasoning.contradiction_detector import (
    ContradictionDetector
)


nli = NLIModel()

verifier = ClaimVerifier(nli)

detector = ContradictionDetector(nli)


# =====================================
# TEST 1: Natural Language Inference
# =====================================

print("\nNLI CONTROLLED TEST")
print("=" * 70)

premise = (
    "The Transformer architecture relies "
    "entirely on attention mechanisms."
)

hypotheses = [
    (
        "The Transformer uses attention mechanisms.",
        "entailment"
    ),
    (
        "The Transformer does not use attention mechanisms.",
        "contradiction"
    ),
    (
        "The Transformer was trained on ten million documents.",
        "neutral"
    )
]

correct = 0

for hypothesis, expected in hypotheses:

    result = nli.predict(
        premise,
        hypothesis
    )

    passed = result["label"] == expected

    correct += int(passed)

    print("\nPremise:", premise)
    print("Hypothesis:", hypothesis)
    print("Expected:", expected)
    print("Predicted:", result["label"])
    print("Confidence:", round(result["confidence"], 4))
    print("Pass:", passed)

print(f"\nNLI tests passed: {correct}/{len(hypotheses)}")


# =====================================
# TEST 2: Claim verification
# =====================================

evidence = [
    {
        "doc_id": "controlled_001",
        "chunk_id": "controlled_001_chunk_0",
        "title": "Synthetic supporting evidence",
        "text": (
            "The Transformer architecture uses "
            "attention mechanisms."
        )
    },
    {
        "doc_id": "controlled_002",
        "chunk_id": "controlled_002_chunk_0",
        "title": "Synthetic conflicting evidence",
        "text": (
            "The Transformer architecture does not "
            "use attention mechanisms."
        )
    }
]

claim = "The Transformer uses attention mechanisms."

print("\nCLAIM VERIFICATION TEST")
print("=" * 70)

cases = [
    ("Supporting evidence only", evidence[:1]),
    ("Contradicting evidence only", evidence[1:]),
    ("Conflicting evidence", evidence),
    ("Missing evidence", [])
]

for name, chunks in cases:

    result = verifier.verify(
        claim,
        chunks
    )

    print("\nCase:", name)
    print("Status:", result["status"])

    print(
        "Supporting:",
        len(result["supporting_evidence"])
    )

    print(
        "Contradicting:",
        len(result["contradicting_evidence"])
    )

    print(
        "Uncertain:",
        len(result["uncertain_evidence"])
    )


# =====================================
# TEST 3: Contradiction detection
# =====================================

print("\nCONTRADICTION DETECTION TEST")
print("=" * 70)

first = {
    "claim": "Model A outperforms Model B.",
    "entity": "Model A vs Model B",
    "dataset": "SQuAD",
    "metric": "F1",
    "reporting_period": "2024",
    "experimental_setting": "same setting",
    "scope": "question answering",
    "definition": "higher F1"
}

second = {
    **first,
    "claim": "Model A does not outperform Model B."
}

different_dataset = {
    **second,
    "dataset": "GLUE"
}

missing_context = {
    "claim": second["claim"]
}

for name, comparison in [
    ("Same context", second),
    ("Different dataset", different_dataset),
    ("Missing context", missing_context)
]:

    result = detector.compare(
        first,
        comparison
    )

    print("\nCase:", name)

    print("Status:", result["status"])

    print(
        "NLI:",
        result["nli_prediction"]
    )

    print(
        "Context differences:",
        result["context_differences"]
    )

    print(
        "Missing context:",
        result["missing_context"]
    )