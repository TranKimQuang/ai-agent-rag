from pathlib import Path
import json
import time

# Reuse the same environment setup and model-loading code as the benchmark.
source = Path(__file__).with_name('evaluate.py').read_text(encoding='utf-8-sig')
exec(source.split('rows = []')[0])
controls = [
    ('Michael Jordan was one of the best players in the NBA.', ['Michael Jordan', 'National Basketball Association', 'Walter Jordan', 'Jordan', '50 Greatest Players in NBA History']),
    ('We use sentiment analysis and natural language processing.', ['Sentiment analysis', 'Natural language processing', 'Question answering']),
    ('The model uses open information extraction and question answering.', ['Open information extraction', 'Question answering', 'Entity linking']),
]
results = []
for text, candidates in controls:
    result = reader(text, candidates=candidates)
    row = {'text': text, 'candidates': candidates, 'spans': [span._asdict() for span in result.spans]}
    results.append(row)
    print(json.dumps(row), flush=True)
Path(__file__).with_name('controls.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
