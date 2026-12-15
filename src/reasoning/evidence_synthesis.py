"""Conservative cross-document synthesis; never equate textual support with truth."""
import re
from src.reasoning.contradiction_detector import ContradictionDetector

DATASETS = ('SQuAD','GLUE','SuperGLUE','Natural Questions','TriviaQA','MS MARCO','BEIR','TruthfulQA','MNLI','SNLI')
METRICS = ('accuracy','F1','BLEU','ROUGE','recall','precision','MRR','nDCG')

def context(record):
    text = record['text']
    out = {'claim': text}
    for key, vocabulary in [('dataset', DATASETS), ('metric', METRICS)]:
        matches = [v for v in vocabulary if re.search(r'\b'+re.escape(v)+r'\b',text,re.I)]
        if matches:
            out[key] = ', '.join(sorted(matches))
    # Publication year is not the reporting period; leave unknown fields unset.
    return out

def enrich_answer(answer, verified, evidence, trace, nli):
    detector = ContradictionDetector(nli)
    for conflict in answer['conflicting_evidence']:
        comparisons = []
        for a in conflict['supporting'][:2]:
            for b in conflict['contradicting'][:2]:
                result = detector.compare(context(a), context(b))
                result['source_ids'] = [a['chunk_id'], b['chunk_id']]
                comparisons.append(result)
        conflict['contextual_review'] = comparisons
        conflict['note'] = 'Potential textual conflict; automatically detected dataset/metric mentions are provisional. Missing context prevents a genuine contradiction conclusion.'
    if not trace or not trace.get('decomposed'):
        return
    by_chunk = {c['chunk_id']:c for c in evidence}
    groups = []
    for step in trace.get('steps', []):
        eligible = set(step['chunk_ids'])
        options = []
        for v in verified:
            if v['status'] != 'supported':
                continue
            for citation in v['supporting_evidence']:
                if citation['chunk_id'] in eligible and citation['chunk_id'] in by_chunk:
                    options.append({'subquery':step['subquery'], 'claim':v['claim'], 'citation':citation})
        groups.append(options)
    # Require two different supported claims from different documents, one per step.
    if len(groups) == 2:
        for a in groups[0]:
            for b in groups[1]:
                if a['citation']['doc_id'] != b['citation']['doc_id'] and a['claim'] != b['claim']:
                    answer['inferences'].append({'type':'cross_document_comparison','claim':'The retrieved sources jointly provide evidence for both retrieval steps; the following is a juxtaposition, not a causal or performance conclusion.','premises':[a,b], 'limitation':'Step membership does not prove complete semantic coverage.'})
                    return
    answer['missing_information'].append({'claim':answer['query'],'reason':'No distinct-document supported claim pair established for both comparison steps.'})
