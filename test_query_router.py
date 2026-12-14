from src.retrieval.query_router import QueryRouter


router = QueryRouter()


test_cases = [
    (
        'Find papers mentioning "BERT"',
        "exact_keyword"
    ),
    (
        "How do language models understand context?",
        "semantic"
    ),
    (
        "Find Transformer papers published after 2020",
        "temporal"
    ),
    (
        "What is the relationship between BERT and Transformers?",
        "relationship"
    ),
    (
        "Compare BERT and GPT in terms of architecture",
        "multi_hop"
    ),
    (
        "attention mechanism",
        "exact_keyword"
    ),
    (
        "large language models evaluation and benchmarking",
        "hybrid"
    ),
    (
        "Why do language models hallucinate?",
        "semantic"
    ),
    (
        "Who introduced the Transformer in 2017?",
        "temporal"
    ),
    (
        "Which model was developed by Google?",
        "relationship"
    )
]


correct = 0

for query, expected_intent in test_cases:

    result = router.route(query)

    passed = result["intent"] == expected_intent

    if passed:
        correct += 1

    print("\n" + "=" * 70)

    print("Query:", query)
    print("Expected intent:", expected_intent)
    print("Predicted intent:", result["intent"])
    print("Retrieval strategy:", result["strategy"])
    print("Test:", "PASS" if passed else "FAIL")


print("\n" + "=" * 70)

print("Passed:", correct, "/", len(test_cases))

print(
    "Test pass rate:",
    round(correct / len(test_cases) * 100, 2),
    "%"
)