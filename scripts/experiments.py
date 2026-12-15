"""Measured retrieval sensitivity and verification ablation; run from project root."""
import sys,json,time,platform,math
from pathlib import Path
from statistics import mean,median
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from src.collection import prepare_collection
from src.retrieval.bm25 import BM25
from src.retrieval.semantic_search import SemanticSearch
from src.retrieval.hybrid_search import HybridSearch
from src.models.nli_model import NLIModel
from src.verification.claim_verifier import ClaimVerifier
root=Path('reports/results'); root.mkdir(parents=True,exist_ok=True)
qs=json.loads(Path('data/evaluation/queries.json').read_text())
model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu')
results=[]
def save():
    (root/'experiments.json').write_text(json.dumps({'hardware':platform.platform(),'processor':platform.machine(),'results':results},indent=2))
def measure(name, search, **meta):
    search(qs[0]['query']); rows=[]
    for q in qs:
        t=time.perf_counter(); found=search(q['query']); elapsed=(time.perf_counter()-t)*1000
        ids=list(dict.fromkeys(x['doc_id'] for x in found)); rel=set(q['relevant_doc_ids']); hits=[int(x in rel) for x in ids]
        rows.append((len(set(ids)&rel)/len(rel),next((1/(i+1) for i,h in enumerate(hits) if h),0),elapsed))
    record=dict(experiment=name,recall=mean(x[0] for x in rows),mrr=mean(x[1] for x in rows),mean_ms=mean(x[2] for x in rows),median_ms=median(x[2] for x in rows),**meta)
    results.append(record);save();print(record,flush=True)
def build(size,encoder):
    _,chunks,_=prepare_collection(size,size//5); t=time.perf_counter()
    dense=SemanticSearch.__new__(SemanticSearch);dense.model=encoder;dense.fit(chunks)
    bm=BM25();bm.fit(chunks)
    return chunks,dense,HybridSearch(bm,dense),(time.perf_counter()-t)*1000
for size in [100,150,300]:
    chunks,dense,hybrid,build_ms=build(size,model)
    measure('chunk_size',lambda q:hybrid.search(q,top_k=5),words=size,chunks=len(chunks),index_ms=build_ms,embedding_bytes=dense.embeddings.nbytes)
    if size==150:
        base=(chunks,dense,hybrid)
        for k in [3,5,10]:measure('retrieval_depth',lambda q:hybrid.search(q,top_k=k),k=k)
chunks,dense,hybrid=base
# Approximate candidate selection via seeded random projection; exact reranking within candidates.
x=normalize(dense.embeddings); rng=np.random.default_rng(42); projection=rng.normal(size=(x.shape[1],32)).astype('float32'); compressed=normalize(x@projection)
def projected(q):
    v=normalize(model.encode([q],convert_to_numpy=True))[0]; p=normalize((v@projection).reshape(1,-1))[0]; candidates=np.argsort(compressed@p)[-50:]; ranked=candidates[np.argsort(x[candidates]@v)[::-1]][:5];return [chunks[i] for i in ranked]
measure('exact_cosine',lambda q:dense.search(q,top_k=5),embedding_bytes=x.nbytes)
measure('approximate_projection',projected,candidate_count=50,projection_dimensions=32,extra_index_bytes=compressed.nbytes+projection.nbytes)
# Context length experiment: change embedding token budget and rebuild embeddings.
original=model.max_seq_length
for length in [128,256]:
    model.max_seq_length=length; _,d,h,ms=build(150,model);measure('embedding_context',lambda q:h.search(q,top_k=5),max_tokens=length,index_ms=ms)
model.max_seq_length=original
# Optional alternate embedding model, small enough for CPU.
if '--alternate' in sys.argv:
    alt=SentenceTransformer('sentence-transformers/paraphrase-MiniLM-L3-v2',device='cpu')
    for enc in [model,alt]:
        _,d,h,ms=build(150,enc);measure('embedding_model',lambda q:h.search(q,top_k=5),model=str(enc[0].auto_model.config._name_or_path),parameters=sum(p.numel() for p in enc.parameters()),index_ms=ms)
# Paired ablation on saved actual candidate claims, same retrieved evidence reconstructed by query.
answers=json.loads((root/'answers.json').read_text()); verifier=ClaimVerifier(NLIModel()); rows=[]
for a in answers:
    for c in a['candidate_claims']:
        evidence=hybrid.search(a['query'],top_k=5)
        t=time.perf_counter(); r=verifier.verify(c['claim'],evidence); elapsed=(time.perf_counter()-t)*1000
        rows.append({'query_id':a['query_id'],'claim':c['claim'],'without_verification':'accepted','with_verification':r['status'],'verification_ms':elapsed})
    print('Ablation',a['query_id'],flush=True)
(root/'verification_ablation.json').write_text(json.dumps({'records':rows,'candidate_count':len(rows),'accepted_without':len(rows),'accepted_with':sum(r['with_verification']=='supported' for r in rows),'mean_verification_ms':mean(r['verification_ms'] for r in rows) if rows else 0,'limitation':'Fixed saved candidates, hybrid evidence for both conditions; acceptance is not correctness. No corrective retrieval in this isolated ablation.'},indent=2))
