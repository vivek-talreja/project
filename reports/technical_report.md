# ScholarLens: Evidence-aware scientific literature investigation

## Abstract
ScholarLens investigates scientific publications using lexical, dense, hybrid, temporal, graph and decomposed retrieval, followed by extractive claim selection and evidence verification. A corpus of 50 ACL Anthology papers yielded 632 chunks. On 50 draft source-grounded questions, hybrid and adaptive retrieval achieved recall of 1.00 against selected relevance labels; adaptive retrieval averaged 43.49 ms. Fine-tuned MiniLM and a TF-IDF logistic baseline both achieved 98.89% accuracy on synthetic held-out-topic intent queries. Verification withheld 42 of 150 candidates in a paired ablation. These results establish prototype behaviour, not independent factual accuracy. AI-assisted answer scoring yielded 60/100 points (48% fully correct); the submitted reference worksheet records 50 verified entries. Human confirmation of these assessments is author-reported in the worksheet, not independently established by this audit.

## 1. Research question and scope
How can an NLP system retrieve, connect and critically evaluate evidence across scientific publications while distinguishing supported findings, conflicting claims and missing information? The prototype is extractive rather than a general-purpose chatbot. It prioritises traceable evidence and abstention over fluent unrestricted generation.

## 2. Dataset and preprocessing
The corpus was collected from ACL Anthology using seed IDs and topical title/abstract filtering on volume pages. One seed returned HTTP 404 and was skipped. The final manifest records 50 publications, 12 PDFs and HTML/JSON representations. The remaining 38 publications are abstract-level. The corpus is convenience sampled and not representative of all NLP research. Source URLs, years, authors and available licence links are retained; paper-specific rights require review. The restore script retrieves fixed IDs instead of redistributing PDFs. PDF text takes priority over HTML and JSON. Cleaning normalises whitespace, joins line-break hyphenation and heuristically removes trailing references. Chunks contain 150 words with 30-word overlap; 632 chunks, 6,779 lexical terms and mean regex-token length 159.24 were observed. Topic classification uses weighted keyword counts in title and body. Exact duplicate detection hashes normalised text; near duplicates use Jaccard similarity over three-word shingles (threshold 0.8). No duplicates were detected in this corpus; controlled duplicates were detected in development. Near duplicates are flagged, not automatically discarded.

## 3. Architecture and methodology
Pipeline: manifest/upload → format loaders → cleaning/classification/deduplication → chunking → BM25 + dense embeddings + entity graph → adaptive router → evidence retrieval → candidate claim extraction → independent source/NLI verification → structured findings and citations. Streamlit exposes manual strategy selection, evidence, trace, verification, comparison and session-local upload. Incremental additions update BM25 statistics, encode new chunks and extend the graph rather than re-encoding the full collection. The controlled incremental test passed.

### Retrieval from scratch
BM25 uses IDF(t)=ln(1+(N-df(t)+0.5)/(df(t)+0.5)). Each unique query term contributes IDF(t) × f(t,d)(k1+1)/(f(t,d)+k1(1-b+b|d|/avgdl)), with k1=1.5 and b=0.75. This rewards term specificity and saturating term frequency while normalising length. Dense retrieval uses 384-dimensional all-MiniLM-L6-v2 embeddings and exact cosine similarity, dot(q,d)/(norm(q)norm(d)). Hybrid reciprocal rank fusion sums 1/(60+rank) over available rankings; missing results contribute zero. Scores are not probabilities. Temporal retrieval filters by explicit publication-year constraints. Graph retrieval weights matched entities, explicit relation patterns and co-occurrences; co-occurrence is not proof of a relation. Comparison queries are split into subqueries and retrieved separately. The router combines rules and learned intent predictions, retaining explicit rule constraints and a provisional 0.30 confidence threshold. Exact-keyword routing is lexical, not a guaranteed phrase-match operator.

### Transformer components
MiniLM provides semantic retrieval and candidate relevance; BERT token classification (dslim/bert-base-NER) extracts general entities augmented by domain rules; cross-encoder/nli-MiniLM2-L6-H768 predicts entailment, contradiction and neutrality. The graph contained 1,411 entities and 7,118 edges; these counts do not measure extraction accuracy. Intent fine-tuning updates MiniLM encoder weights and a linear classification head using cross-entropy, AdamW, learning rate 2e-5, batch 16, three epochs, seed 42. The baseline uses TF-IDF and logistic regression. Five classes are exact_keyword, semantic, temporal, relationship and multi_hop. Hybrid is a rule fallback.

### Evidence reasoning and verification
Candidate sentences are ranked by embedding similarity to the question. Verification uses exact normalised source matches and sentence-level NLI on lexically overlapping evidence, with entailment and contradiction thresholds of 0.8. Exact source match establishes provenance, not truth or independent corroboration. Insufficient evidence triggers additional hybrid retrieval; unresolved claims are withheld. Conflicting evidence is separated from supported facts. Final synthesis requires distinct supported claims from different publications assigned to different comparison steps; it juxtaposes premises rather than asserting causality or superiority. Contextual contradiction review detects dataset and metric mentions; unknown entity, scope, reporting period, definition or experimental setting prevents confident genuine-contradiction conclusions. Corrective retrieval can bypass temporal constraints; this is a limitation. The final synthesis upgrade passed integration smoke tests, not independent quality evaluation.

## 4. Evaluation design
50 source-derived questions with draft reference answers and selected relevant document IDs, separate from the synthetic intent training set. Four retrieval strategies were evaluated on the same questions. Top five chunks were deduplicated to document IDs. Recall is retrieved labelled relevant IDs divided by all labelled relevant IDs; MRR is reciprocal rank of first labelled relevant document; nDCG uses binary relevance and logarithmic rank discount. Labels are non-exhaustive and questions were constructed from known publications. The benchmark was also used for sensitivity experiments, so it is not an untouched final test after design selection. The reference worksheet records 50 entries marked verified against publication abstracts. ChatGPT initially assessed the supplied abstracts and selected original sources and scored saved supported claims using 0 (incorrect or irrelevant), 1 (partial), and 2 (correct and sufficiently complete). The author must confirm that the recorded manual checks and scores reflect actual review. These are AI-assisted assessments, not a blinded independent evaluation.

## 5. Results
| Strategy | Recall@5 | MRR@5 | nDCG@5 | Mean ms | Median ms |
|---|---:|---:|---:|---:|---:|
| BM25 | .99 | .9867 | .9823 | 57.01 | 50.87 |
| Semantic | .99 | .9467 | .9527 | 49.40 | 23.87 |
| Hybrid | 1.00 | .9800 | .9852 | 63.50 | 61.92 |
| Adaptive | 1.00 | .9567 | .9679 | 43.49 | 23.90 |

Hybrid maximised nDCG; BM25 maximised MRR. Adaptive preserved labelled recall while averaging 31.5% lower latency than hybrid, at lower ranking quality. Single-run timings are descriptive. Both intent models scored 89/90 correct, macro F1 .98888, on 270 training and 90 held-out-topic test examples. Shared synthetic templates limit generalisation; no Transformer advantage was observed. Training losses were 1.5774, 1.4978 and 1.3992.

The pre-final-synthesis answer evaluation produced 135 accepted claims over 50 queries, mean latency approximately 1.00 s, median 0.90 s, no abstentions. This does not imply correctness. Q01 asked how DPR learns representations; the answer instead described RocketQA training strategies and sparse retrieval background. Relevant retrieval does not guarantee a direct answer. Controlled out-of-range temporal query after 2027 returned no evidence and abstained; the comparison of SelfCheckGPT and TruthfulQA retrieved both publications. These are functional examples, not measured reasoning accuracy.

### Answer quality and failure analysis
| Score | Count | Share |
|---|---:|---:|
| 2 — fully correct | 24 | 48% |
| 1 — partially correct | 12 | 24% |
| 0 — incorrect or insufficient | 14 | 28% |

Mean score = (24×2 + 12)/50 = 1.20/2; normalised score = 60%. At least partially correct: 72%. These scores concern saved pre-Batch-5 supported claims, not a new evaluation of the final application. Q01 omitted the dual encoder; Q02 omitted the requested numerical improvement; Q05 supplied the language count but not data volume. These illustrate relevance, numerical completeness and evidence-selection failures. Perfect labelled retrieval recall does not establish answer correctness. The scoring is AI-assisted and susceptible to reviewer bias; no inter-rater agreement was measured.

### Final prototype checks
The final integration run loaded 50 documents and 632 chunks, built the graph, retrieved both comparison publications, abstained on the future-year query and passed incremental indexing. Streamlit startup completed. Five application screenshots are included in [screenshots](screenshots/). These are demonstration artifacts, not quantitative reasoning validation. No new answer-quality benchmark was run after synthesis integration.

## 6. Resource optimisation
CPU execution on the author's MacBook Air, Python 3.12.16; exact processor and RAM not supplied. Native crash during embeddings resolved with thread restrictions. Timings below are from that experimental run; indexing time covers the script's build operation, not total application startup. Embedding bytes exclude model and graph memory.

| Words | Chunks | Recall | MRR | Index seconds | Embedding bytes |
|---:|---:|---:|---:|---:|---:|
|100|947|.99|.98|32.18|1454592|
|150|632|1.00|.98|22.29|970752|
|300|328|1.00|.97|11.05|503808|

150 words balances ranking and cost. Top 3/5/10 recall was .97/1.00/1.00, MRR .98 each; retain five. Exact cosine recall .99, MRR .9467, mean 10.41 ms; 32-dimensional random projection with 50 candidates and exact reranking gave .91, .8867, 10.21 ms and 130048 extra bytes. Retain exact search for this small corpus. Embedding context 128/256 tokens yielded recall 1.00/1.00, MRR .99/.98, index 8.88/22.09 s; shorter context risks truncating details. This is embedding context, not generative context. L6/L3 models had 22,713,216/17,389,824 parameters, recall 1.00/.99, MRR .98/.98, index 22.32/4.80 s and retrieval 49.10/46.25 ms. Model context settings may confound speed. Keep L6 for recall; L3 is an efficient alternative. Extractive answer latency is measured above; no generative LLM latency exists.

## 7. Verification ablation
Fixed 150 candidates, same hybrid evidence, no corrective retrieval: unconditional acceptance 150; verification supported 108, insufficient 21, conflicting 20, contradicted 1. Acceptance fell 28 percentage points; mean verification cost 187.55 ms per claim. This measures selectivity, not accuracy improvement. Independent claim labels are absent. Results precede the final synthesis upgrade.

## 8. Limitations and conclusion
Mixed full-text/abstract coverage, convenience sampling, incomplete relevance judgments, synthetic intent templates, heuristic preprocessing and graph relations, NLI domain shift, lexical sentence filtering, source-match self-support and incomplete context extraction limit reliability. The system can retrieve both sides of a comparison without answering it completely. No independently measured NER or contradiction accuracy is available; answer scores are AI-assisted and historical. Session uploads are not durable. Exact indexing scales linearly. Final synthesis is conservative and not unrestricted multi-hop deduction. ScholarLens demonstrates adaptive evidence retrieval and verification with measured tradeoffs; future work requires independently judged queries, claim-level accuracy, harder unseen comparisons, robust context extraction and larger-scale tests.

## References and reproducibility
ACL Anthology: https://aclanthology.org/ (individual publication URLs in corpus manifest). Model cards: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 ; https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2 ; https://huggingface.co/dslim/bert-base-NER ; https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768 . BM25: Robertson and Zaragoza, The Probabilistic Relevance Framework: BM25 and Beyond (2009). RRF: Cormack, Clarke and Buettcher, Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods (2009). Raw measured outputs and scripts are retained in the repository. See README for reproduction and AI usage declaration for assistance.
