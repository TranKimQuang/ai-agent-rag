import json,hashlib
from pathlib import Path
import pyarrow.parquet as pq
from scripts.prepare_qasper_parquet_subset import parquet_row_to_original
root=Path('evaluation'); base=root/'ontology_root_cause_development_v1/oracle_results.json'; r=json.loads(base.read_text(encoding='utf8')); data=root/'qasper_document_scoped_development_v10/qasper_development.json'; d=json.loads(data.read_text(encoding='utf8')); assert hashlib.sha256(data.read_bytes()).hexdigest()==r['dataset_sha256']; chunks={c['id']:c for c in d['chunks']}; source=Path('output/qasper-protocol-source/qasper-train.parquet'); papers=dict(parquet_row_to_original(v) for v in pq.read_table(source).to_pylist()); out=[]
for x in r['rows']:
 if not (set(x['gold'])&set(x['candidate_pool'])) or set(x['gold'])&set(x['rankings']['observed']): continue
 q=next(q for q in papers[x['paper']]['qas'] if q['question_id']==x['question_id']); answers=[{'unanswerable':v['answer']['unanswerable'],'yes_no':v['answer']['yes_no'],'free_form_answer':v['answer']['free_form_answer'],'extractive_spans':v['answer']['extractive_spans'],'evidence_count':len(v['answer']['evidence'])} for v in q['answers']]; out.append({'case':len(out)+1,'question_id':x['question_id'],'paper':x['paper'],'question':x['query'],'answers':answers,'gold':[chunks[c] for c in x['gold']],'predicted':[chunks[c] for c in x['rankings']['observed']]})
assert len(out)==16; path=root/'qasper_evidence_label_audit_v1/packet.json'; path.write_text(json.dumps({'dataset_sha256':r['dataset_sha256'],'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'oracle_sha256':hashlib.sha256(base.read_bytes()).hexdigest(),'rows':out},indent=2,ensure_ascii=False)+'\n',encoding='utf8'); print('Packet generated',len(out))
