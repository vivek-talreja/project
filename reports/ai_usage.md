# AI usage declaration — draft for author confirmation
ChatGPT was used extensively to plan the architecture, generate and revise Python modules, prepare evaluation questions from supplied abstracts, interpret terminal outputs and draft documentation. The author executed the scripts locally and supplied actual outputs. AI-generated code was not independently executed by ChatGPT against the local models. No fabricated experimental results are presented.

| Representative prompt / task (paraphrased) | AI contribution | Verification or correction |
|---|---|---|
| Plan an intelligent scientific literature investigation system | Architecture, module boundaries, retrieval and evaluation plan | Author reviewed examination requirements |
| Implement BM25, dense retrieval and hybrid search | Custom BM25, cosine ranking, reciprocal rank fusion | Local retrieval smoke tests |
| Add NER, graph and contradiction detection | Transformer pipelines, domain rules, graph search and NLI | Controlled examples; plural entity rule corrected |
| Improve verification and build Streamlit | Sentence-level verification, source match, corrective retrieval and interface | Local end-to-end tests; exact match is not independent corroboration |
| Complete project before morning deadline | Corpus collector, fine-tuning, incremental indexing and app upgrades | Local 50-paper collection, 90-query classifier test and incremental test |
| Prepare evaluation from actual abstracts | 50 draft questions, reference answers and relevance labels | AI-assisted review followed by author worksheet recording 50 verified entries; author must confirm actual checks |
| Measure resource tradeoffs and ablation | Experimental scripts and interpretation | Local measurements; native crash resolved by restricted threading |
| Add cross-document synthesis | Supported-premise juxtaposition and heuristic context comparison | Integration smoke test passed; synthesis quality not independently established |
| Prepare final documentation | README, report and reproduction helper | Author must review, correct and confirm before submission |
| Review reference answers and score generated answers using the 0–2 rubric | AI-assisted assessment of 50 references and 50 saved responses; suggested notes and scores | Author incorporated CSVs; 24/12/14 scores for 2/1/0. Human confirmation must reflect actual source review, not merely status edits. |

The author should append exact prompts or a conversation export where appropriate, record any further manual modifications, and confirm the final review status. External pretrained resources: Hugging Face model repositories for all-MiniLM-L6-v2, paraphrase-MiniLM-L3-v2, dslim/bert-base-NER and cross-encoder/nli-MiniLM2-L6-H768; ACL Anthology publication sources in the manifest.

Final archive audit: Python files parsed successfully; evaluation counts checked; fresh installation and model execution were not repeated by ChatGPT.
