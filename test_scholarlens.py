from src.ingestion.ingestion_manager import (
    load_collection
)

from src.processing.document_processor import (
    process_document
)

from src.scholarlens import ScholarLens


documents = load_collection(
    "data/raw/manifest.json"
)

all_chunks = []

for document in documents.values():

    processed = process_document(document)

    all_chunks.extend(processed["chunks"])


system = ScholarLens()

system.fit(all_chunks)


queries = [
    "How are large language models evaluated?",
    "How are Transformers related to attention mechanisms?",
    "Compare BERT and GPT in terms of architecture",
    "Find papers published after 2027",
    "How does photosynthesis occur in plants?"
]


for query in queries:

    print("\n" + "=" * 70)
    print("QUERY:", query)
    print("=" * 70)

    response = system.investigate(
        query,
        top_k=3,
        max_claims=3
    )

    answer = response["answer"]

    print("Intent:", response["intent"])

    print(
        "Retrieval strategy:",
        response["actual_strategy"]
    )

    print(
        "Retrieved chunks:",
        len(response["retrieved_evidence"])
    )

    print(
        "Candidate claims:",
        len(response["candidate_claims"])
    )

    print(
        "Total latency:",
        round(response["total_latency_ms"], 2),
        "ms"
    )

    print("\nSUPPORTED FINDINGS")

    for finding in answer["supported_facts"]:

        print("\nClaim:", finding["claim"])

        for citation in finding["citations"][:2]:

            print(
                "Source:",
                citation["chunk_id"],
                "| Confidence:",            
                round(citation["confidence"], 4)
                if citation["confidence"] is not None
                else "Exact source match"

            )

    print("\nCONFLICTING EVIDENCE")

    for conflict in answer["conflicting_evidence"]:

        print(conflict["claim"])

    print("\nCONTRADICTED CLAIMS")

    for claim in answer["contradicted_claims"]:

        print(claim["claim"])

    print("\nMISSING INFORMATION")

    for missing in answer["missing_information"]:

        print(missing)

    print("\nUNCERTAINTY")

    for uncertainty in answer["uncertainty"]:

        print("-", uncertainty)

    print("\nAbstained:", answer["abstained"])