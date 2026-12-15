import sys,json,time,csv,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.collection import prepare_collection
from src.scholarlens import ScholarLens
from statistics import mean,median
root=Path("reports/results"); root.mkdir(parents=True,exist_ok=True)
queries=json.loads(Path("data/evaluation/queries.json").read_text())
docs,chunks,duplicates=prepare_collection()
system=ScholarLens(); system.fit(chunks)
engine=system.retrieval_engine
records=[]
for q in queries:
    relevant=set(q["relevant_doc_ids"])
    for strategy in ["bm25","semantic","hybrid","auto"]:
        r=engine.search(q["query"],top_k=5,strategy=strategy)
        ids=list(dict.fromkeys(x["doc_id"] for x in r["results"]))
        hits=[int(x in relevant) for x in ids]
        dcg=sum(h/math.log2(i+2) for i,h in enumerate(hits))
        ideal=sum(1/math.log2(i+2) for i in range(min(5,len(relevant))))
        records.append(dict(query_id=q["query_id"],strategy=strategy,actual_strategy=r["actual_strategy"],recall=len(set(ids)&relevant)/len(relevant),mrr=next((1/(i+1) for i,h in enumerate(hits) if h),0),ndcg=dcg/ideal,latency_ms=r["latency_ms"],retrieved=ids))
    print(q["query_id"],flush=True)
summary={}
for s in ["bm25","semantic","hybrid","auto"]:
    subset=[r for r in records if r["strategy"]==s]
    summary[s]={k:mean(r[k] for r in subset) for k in ["recall","mrr","ndcg","latency_ms"]}
    summary[s]["median_latency_ms"]=median(r["latency_ms"] for r in subset)
(root/"retrieval.json").write_text(json.dumps(dict(summary=summary,records=records,limitation="Abstract-derived draft relevance labels; unjudged documents may also be relevant. Top five chunks deduplicated to document IDs."),indent=2))
print(json.dumps(summary,indent=2))
answers=[]
for q in queries:
    r=system.investigate(q["query"],top_k=5,max_claims=3)
    a=r["answer"]
    answers.append(dict(query_id=q["query_id"],query=q["query"],reference_answer=q["reference_answer"],supported_claims=[x["claim"] for x in a["supported_facts"]],abstained=a["abstained"],latency_ms=r["total_latency_ms"],candidate_claims=r["candidate_claims"],verified_claims=r["verified_claims"]))
    (root/"answers.json").write_text(json.dumps(answers,indent=2,default=str))
    print("Answer",q["query_id"],flush=True)
with (root/"answer_review.csv").open("w") as f:
    w=csv.writer(f);w.writerow(["query_id","query","reference_answer","supported_claims","abstained","correctness_0_1_2","notes"])
    for a in answers:w.writerow([a[k] for k in ["query_id","query","reference_answer","supported_claims","abstained"]]+["",""])
