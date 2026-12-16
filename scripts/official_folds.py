"""Create nested validation caches from the original seed-42 CSR without retokenizing."""
import argparse
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from validation_audit import topics, ROOT, OUT

sys.path.insert(0, str(ROOT/'experiments/experiment_4'))
from experiment_4 import build_prompt_grouped_split

BASE = ROOT/'models/experiment_6_oof'


def assignment(official):
    table = official.groupby('prompt_id').n_words.mean().to_frame()
    table['topic'] = topics(official)
    table = table.sort_values(['topic','n_words'])
    rng = np.random.default_rng(42)
    table['fold'] = np.concatenate([rng.permutation(5) for _ in range(30)])
    return table


def split_masks(df, table):
    official = df.is_official
    external = ~official
    # Discard flagged groups even if only one generation in a group was flagged.
    exclude = df.prompt_id.isin(df.prompt_id[df.flag_near_train_prompt | official])
    clean = df.text.str.lower().str.replace(r'\W+', '', regex=True)
    exclude |= df.prompt_id.isin(df.prompt_id[external & clean.isin(clean[official])])
    _, val, _ = build_prompt_grouped_split(df, 'prompt_group', .2, 42)
    dev = external & ~exclude & val
    train_ext = external & ~exclude & ~val
    assert not set(clean[train_ext]).intersection(clean[dev])
    assert not clean[official].duplicated().any()
    for f in range(5):
        test = official & df.prompt_id.isin(table.index[table.fold == f])
        train = train_ext | (official & ~test)
        assert not set(df.prompt_id[train]).intersection(df.prompt_id[dev | test])
        assert df[test].model.nunique() == 18 and df[test].prompt_id.nunique() == 30
        yield tuple(x.to_numpy() for x in (train, dev, test))


def build(df, splits, requested):
    cache = torch.load(ROOT/'models/experiment_4/.cache/passages_prompt_group_vf0p200_s42.pt',
                       weights_only=False, map_location='cpu')
    tr, va, _ = build_prompt_grouped_split(df, 'prompt_group', .2, 42)
    order = np.r_[np.flatnonzero(tr), np.flatnonzero(va)]
    parts = [cache[k] for k in ['train_csr','val_csr']]
    lengths = np.concatenate([np.diff(p['offsets'].numpy()) for p in parts])
    flat = np.concatenate([p['flat_ids'].numpy() for p in parts])
    passages = np.split(flat, np.cumsum(lengths)[:-1])
    models = cache['models']
    labels = np.concatenate([p['labels'].numpy() for p in parts])
    assert np.array_equal(np.array(models)[labels], df.model.to_numpy()[order])
    reverse = order.argsort()

    def pack(mask):
        loc = reverse[mask]
        return dict(flat_ids=torch.from_numpy(np.concatenate([passages[i] for i in loc])),
                    offsets=torch.from_numpy(np.r_[0, lengths[loc].cumsum()]),
                    labels=torch.from_numpy(labels[loc]).long(),
                    prompt_gids=torch.tensor(pd.factorize(df.prompt_id[mask])[0], dtype=torch.int32))

    for f in requested:
        train, dev, test = splits[f]
        stats = dict(val_mode='outer_fold', fold=f, split_seed=42, prompt_overlap=0,
                     total_rows_csv=len(df),train_unique_prompts=df.prompt_id[train].nunique(),
                     val_unique_prompts=df.prompt_id[dev].nunique())
        data = {k:cache[k] for k in ['models','active_token_ids','vocab_size']}
        for name, mask in [('train',train),('val',dev),('official_val',test)]:
            data[name+'_csr'] = pack(mask)
            stats[name+'_rows'] = int(mask.sum())
            stats['per_model_'+name+'_rows'] = df.model[mask].value_counts().to_dict()
        folder = BASE/f'fold{f}'
        folder.mkdir(parents=True,exist_ok=True)
        torch.save(dict(data,split_stats=stats), folder/'cache.pt')
        print('Saved', folder, flush=True)


def combine(df, splits):
    frames = []
    for f, (_,_,test) in enumerate(splits):
        path, = (BASE/f'fold{f}').glob('*_oof.npz')
        data = np.load(path)
        rows = df.loc[test, ['id','prompt_id','model']].copy()
        assert np.array_equal(rows.model, data['models'][data['labels']])
        rows['prediction'] = data['models'][data['scores'].argmax(1)]
        rows['fold'] = f
        frames.append(rows)
    oof = pd.concat(frames)
    assert oof.id.nunique() == len(oof) == 2699
    oof.to_csv(OUT/'official_oof.csv',index=False)
    print('OOF balanced accuracy', (oof.model==oof.prediction).groupby(oof.model).mean().mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', nargs='+', type=int, choices=range(5))
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--combine', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT/'aggregated_train.csv',keep_default_na=False)
    table = assignment(df[df.is_official])
    table.to_csv(OUT/'folds.csv')
    splits = list(split_masks(df,table))
    assert np.array_equal(np.sum([s[2] for s in splits],axis=0),df.is_official)
    print('Train / early stop / outer validation', [[int(m.sum()) for m in s] for s in splits])
    if args.build:
        build(df,splits,args.build)
    if args.train:
        for f in args.build or range(5):
            folder = BASE/f'fold{f}'
            if not (folder/'cache.pt').exists():
                raise FileNotFoundError(folder/'cache.pt')
            subprocess.run([sys.executable, str(ROOT/'experiments/experiment_6/experiment_6_optimized.py'),
                            '--cache-path',str(folder/'cache.pt'),'--out-dir',str(folder),
                            '--out-plots-dir',str(OUT/f'fold{f}'),'--variants','dw_k3_eca_in',
                            '--es-metric','val_passage_balanced_acc','--skip-linear-probe'],check=True)
    if args.combine:
        combine(df,splits)


if __name__ == '__main__':
    main()
