"""Download candidates to HF cache and export normalized unique passages for review."""
import csv, hashlib, json, sys, unicodedata
from pathlib import Path
from collections import Counter
import huggingface_hub as hf
import pyarrow.parquet as pq

root = Path(__file__).resolve().parent.parent
out = root / 'data/external/overlap_audit'
out.mkdir(exist_ok=True, parents=True)

def key(text):
    normalized = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
    return hashlib.sha256(normalized.encode()).digest()

def passages(path, labels):
    if path.suffix == '.jsonl':
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                yield r['label'], r['prompt'][-1]['content']
        return
    table = pq.read_table(path, columns=['model_a', 'model_b'])
    if labels.isdisjoint(table['model_a'].to_pylist() + table['model_b'].to_pylist()):
        for column in table.columns:
            for model in column.to_pylist():
                yield model, None
        return
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            for side in 'ab':
                # Earlier turns can belong to different models.
                model = row['model_'+side]
                if model not in labels:
                    yield model, None
                    continue
                conversation = row['conversation_'+side]
                if isinstance(conversation, str):
                    conversation = json.loads(conversation)
                turn = conversation[-1]
                if turn['role'] != 'assistant':
                    continue
                body = turn['content']
                if isinstance(body, list):
                    body = ' '.join(p['text'] for p in body if p['type']=='text')
                yield row['model_'+side], body

def audit(files, directory):
    known = set()
    for name in ['aggregated_train.csv','data/test.csv']:
        with (root/name).open(newline='') as f:
            known.update(key(r['text']) for r in csv.DictReader(f))
    with (root/'data/train.csv').open(newline='') as f:
        labels = {r['model'] for r in csv.DictReader(f)}
    keep, conflicts, counts = {}, set(), {}
    for source, paths in files.items():
        models, stats = Counter(), Counter()
        for path in paths:
            for model, text in passages(path, labels):
                models[model] += 1
                if model not in labels or not text:
                    continue
                k = key(text)
                if k in known:
                    stats['existing'] += 1
                elif k in keep:
                    stats['repeated'] += 1
                    if keep[k][0] != model:
                        conflicts.add(k)
                else:
                    keep[k] = (model,text,source)
        counts[source] = dict(models=models, missing=sorted(labels-set(models)), **stats)
    with (directory/'candidates.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['model','text','source'])
        w.writerows(v for k,v in keep.items() if k not in conflicts)
    counts.update(conflicts=len(conflicts), candidates=len(keep)-len(conflicts))
    (directory/'audit.json').write_text(json.dumps(counts,indent=2))
    print(counts)

if __name__ == '__main__':
    files = {}
    for repo, pattern in [('sangramrout/name-that-llm-halo-train','final/clf_pool_final.jsonl'),
                          ('lmarena-ai/arena-expert-5k','*.parquet')]:
        try:
            folder = Path(hf.snapshot_download(repo,repo_type='dataset',allow_patterns=pattern))
            paths = list(folder.rglob(pattern))
            if not paths:
                raise ValueError('No matching files')
            files[repo] = paths
        except Exception as exc:
            print(repo,exc,file=sys.stderr)
    if files:
        audit(files,out)
    sys.exit(int(len(files)!=2))
