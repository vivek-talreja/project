# ScholarLens
Scientific literature investigation prototype: adaptive retrieval, evidence extraction, verification and conservative cross-document synthesis. No paid API or generative LLM required.

## Reproduce
Tested by the author on macOS, Python 3.12.16, CPU. From repository root in a fresh environment:

```bash
python -m pip install -r requirements.txt
python scripts/restore_corpus.py
python scripts/train_intent.py
python scripts/test_corpus.py
python -m streamlit run app.py
```

Open http://localhost:8501. First startup downloads pretrained models and builds the graph; allow time. The manifest fixes the 50 ACL Anthology IDs and 12 PDF selections; remote content may change. Downloaded paper files and trained weights are not required in Git. Review paper-specific rights before redistribution. The other 38 papers use abstract-level content. The collection is not a systematic literature review.

## Usage
Select auto or a manual strategy, enter a question and click Investigate. Inspect findings, citations, retrieved evidence, reasoning trace and verification. Try `Compare SelfCheckGPT and TruthfulQA` or `Find retrieval papers after 2027`. Use the comparison button for BM25/semantic/hybrid. Upload PDF, HTML, JSON or TXT and click Add to index; uploads are session-local. A JSON upload should follow the metadata schema in the ingestion loader. Co-occurrence edges are not verified factual relations.

## Evaluation
Existing results are in `reports/results`. The 50 questions and review worksheet are in `data/evaluation`. The reference worksheet records 50 verified entries; the author must confirm actual source checks. Saved answer scores are AI-assisted (60% normalised), not independent blinded judgments. Run `python scripts/evaluate.py` to regenerate retrieval and answer results (back up existing results and review CSV first). Run `python scripts/experiments.py --alternate` for sensitivity and verification ablation. If native threading crashes on macOS, set TOKENIZERS_PARALLELISM=false and OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS to 1 before launching Python. Historical answer results precede final synthesis upgrade. See [technical report](reports/technical_report.md) and [AI usage](reports/ai_usage.md).

## Submission notes
The five demonstration screenshots are in `reports/screenshots/`. Historical evaluation files are preserved; rerunning evaluation may overwrite review worksheets. Fresh-environment reproduction has not been independently tested.
