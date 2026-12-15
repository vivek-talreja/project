import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.collection import prepare_collection
from src.scholarlens import ScholarLens

docs, chunks, duplicates = prepare_collection()
print("Documents:", len(docs), "Chunks:", len(chunks), "Duplicates:", duplicates, flush=True)
system = ScholarLens()
system.fit(chunks)
for q in ["How does dense passage retrieval work?", "Compare SelfCheckGPT and TruthfulQA", "Find retrieval papers after 2027"]:
    r = system.investigate(q, top_k=3, max_claims=2)
    print(q, r["actual_strategy"], r["answer"]["abstained"], [(x["title"], x["chunk_id"]) for x in r["retrieved_evidence"]], flush=True)
engine = system.retrieval_engine
before = len(engine.documents)
engine.add([dict(chunk_id="incremental_test_0", doc_id="incremental_test", title="Synthetic indexing test", year=2026, text="Zebraquartz is a synthetic indexing test token.")])
assert len(engine.documents) == before + 1
assert len(engine.semantic_search.embeddings) == before + 1
assert engine.search("Zebraquartz", strategy="bm25")["results"][0]["doc_id"] == "incremental_test"
print("Incremental test passed")
