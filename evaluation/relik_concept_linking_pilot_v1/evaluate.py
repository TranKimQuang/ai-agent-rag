import csv
import json
import time
from pathlib import Path

import torch

# ReLiK 1.0.7 passes sys.maxsize to csv on import; Windows uses a 32-bit C long.
field_size_limit = csv.field_size_limit
csv.field_size_limit = lambda limit=None: field_size_limit() if limit is None else field_size_limit(min(limit, 2**31 - 1))
try:
    from relik import Relik
finally:
    csv.field_size_limit = field_size_limit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'evaluation/qasper_taxonomy_concept_development_v22'
OUTPUT = Path(__file__).resolve().parent / 'result.json'
MODEL = 'sapienzanlp/relik-entity-linking-small'
torch.set_num_threads(4)
with (DATA / 'taxonomy_concept_catalog.csv').open(encoding='utf-8-sig', newline='') as stream:
    catalog = list(csv.DictReader(stream))
labels = {row['preferred_label']: row['concept_id'] for row in catalog}
questions = json.loads((DATA / 'locked_labels_40.json').read_text(encoding='utf-8-sig'))
baseline = json.loads((DATA / 'fixed_prediction_once.json').read_text(encoding='utf-8-sig'))

started = time.perf_counter()
reader = Relik.from_pretrained(MODEL, retriever=None, device='cpu')
load_seconds = time.perf_counter() - started
print(f'LOADED {load_seconds:.2f}s', flush=True)
rows = []
for question in questions:
    started = time.perf_counter()
    answer = reader(question['text'], candidates=list(labels))
    elapsed = time.perf_counter() - started
    result = sorted({labels[span.label] for span in answer.spans if span.label in labels})
    rows.append({'id': question['review_id'], 'text': question['text'], 'gold': question['gold_concepts'], 'prediction': result, 'spans': [span._asdict() for span in answer.spans], 'seconds': elapsed})
    print(f"{question['review_id']} {elapsed:.2f}s: {result}", flush=True)
    OUTPUT.write_text(json.dumps({'model': MODEL, 'candidate_scope': list(labels.values()), 'load_seconds': load_seconds, 'rows': rows}, indent=2), encoding='utf-8')

def metrics(pairs):
    pairs = [(set(gold), set(pred)) for gold, pred in pairs]
    tp = sum(len(gold & pred) for gold, pred in pairs)
    predicted = sum(len(pred) for _, pred in pairs)
    positives = sum(len(gold) for gold, _ in pairs)
    precision = tp / predicted if predicted else 0.0
    recall = tp / positives if positives else 0.0
    return {'precision': precision, 'recall': recall, 'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0, 'exact_match': sum(gold == pred for gold, pred in pairs) / len(pairs), 'true_positive': tp, 'predicted': predicted, 'gold': positives}

scope = set(labels.values())
summary = {'relik': metrics((r['gold'], r['prediction']) for r in rows)}
for name, key in [('whole_query', 'baseline_concepts'), ('phrase_first', 'phrase_concepts')]:
    summary[name] = metrics((r['gold_concepts'], set(r[key]) & scope) for r in baseline['rows'])
result = {'model': MODEL, 'candidate_scope': list(labels.values()), 'load_seconds': load_seconds, 'mean_seconds': sum(r['seconds'] for r in rows) / len(rows), 'metrics': summary, 'rows': rows}
OUTPUT.write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2), flush=True)
