"""Score saved predictions. Historical scores come from experiment_5/README and docs/experiments."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'plots/lb_validation'


def topics(panels):
    # The competition does not supply prompt text. Pool responses to suppress author style.
    texts = panels.groupby('prompt_id').text.agg(' '.join)
    x = TfidfVectorizer(stop_words='english', min_df=2, max_df=.6, sublinear_tf=True).fit_transform(texts)
    with threadpool_limits(limits=1):
        labels = KMeans(8, random_state=42, n_init=10).fit_predict(x)
    return pd.Series(labels, index=texts.index)


def panel_weights(d):
    ref = pd.read_csv(ROOT/'data/train.csv')
    ref['n_words'] = ref.text.str.split().str.len()
    panel = d.groupby('prompt_id').model.transform('nunique').eq(18)
    x = d[panel].copy()
    clusters = topics(pd.concat([ref, x[~x.is_official]]))
    edges = ref.n_words.quantile([.1,.25,.5,.75,.9]).to_numpy()
    for frame in (ref, x):
        frame['topic'] = frame.prompt_id.map(clusters)
        frame['length'] = np.digitize(frame.n_words, edges)
        frame['paragraph'] = frame.text.str.contains(r'\n')
    w = 1 / x.groupby(['model','prompt_id']).model.transform('size')
    # Rake to official model-specific lengths and aggregate topic/format frequencies.
    # Clip updates so rare bins cannot dominate.
    for _ in range(4):
        for cols in [['topic'], ['paragraph'], ['model','length'], ['model']]:
            target = ref.groupby(cols).size()/len(ref)
            observed = w.groupby([x[c] for c in cols]).sum()/w.sum()
            ratio = (target.reindex(observed.index, fill_value=0)/observed).clip(.5, 2)
            idx = pd.MultiIndex.from_frame(x[cols]) if len(cols)>1 else x[cols[0]]
            w *= ratio.reindex(idx).to_numpy()
    x['weight'] = w
    x[['id','prompt_id','model','topic','length','paragraph','source','weight']].to_csv(OUT/'panels.csv', index=False)
    # A second estimator keeps partial panels but reduces domination by large providers.
    strata = d[['model','prompt_id','source','gen_route']].copy()
    strata['length'] = np.digitize(d.n_words, edges)
    group = ['model','source','gen_route']
    weights = 1 / np.sqrt(strata.groupby(group).model.transform('size'))
    weights /= strata.groupby(['model','prompt_id']).model.transform('size')
    target = ref.groupby(['model','length']).size()
    denom = weights.groupby([d.model,strata.length]).sum()
    ratio = target / denom
    idx = pd.MultiIndex.from_frame(strata[['model','length']])
    weights *= ratio.reindex(idx).to_numpy()
    assert np.isfinite(weights).all()
    return panel, w.reindex(d.index, fill_value=0), weights


def main():
    d = pd.read_csv(OUT/'rows.csv.gz', keep_default_na=False)
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=Path, help='CSV with unique id and prediction columns')
    parser.add_argument('--name', help='New run name')
    args = parser.parse_args()
    if args.predictions:
        incoming = pd.read_csv(args.predictions, dtype=str).set_index('id', verify_integrity=True)
        if not args.name or not args.name.replace('_','').isalnum():
            parser.error('Use an alphanumeric run name with optional underscores')
        if not d.id.is_unique or set(d.id) != set(incoming.index):
            parser.error('Prediction IDs must exactly match the validation rows')
        new = incoming.loc[d.id, 'prediction']
        if not new.isin(d.model.unique()).all():
            parser.error('Unknown model name')
        with (OUT/(args.name+'.npy')).open('xb') as f:
            np.save(f, new.to_numpy(dtype=str))
    assert not d.overlap.any() and d.model.nunique() == 18
    panel, matched, source = panel_weights(d)
    equal = panel / d.groupby(['prompt_id','model']).model.transform('size')
    masks = dict(full=np.ones(len(d)), official=d.is_official, panel=panel,
                 equal_panel=equal, matched=matched, source=source)
    history = pd.read_csv(Path(__file__).with_name('lb_history.csv')).set_index('key')
    rows = {}
    panel_hits = {}
    for path in sorted(OUT.glob('*.npy')):
        pred = np.load(path)
        valid = pred != ''
        assert set(pred[valid]) <= set(d.model)
        hits = pred == d.model
        if valid.all():
            panel_hits[path.stem] = hits[panel].groupby([d.prompt_id,d.model]).mean().groupby(level=0).mean()
        row = {}
        for name, weights in masks.items():
            w = pd.Series(np.asarray(weights, dtype=float)*valid)
            den = w.groupby(d.model).sum()
            row[name] = ((w*hits).groupby(d.model).sum()/den).mean() if den.min()>0 else np.nan
        rows[path.stem] = row
    if 'original' in panel_hits:
        by_prompt = pd.DataFrame(panel_hits)
        rng = np.random.default_rng(42)
        counts = rng.multinomial(len(by_prompt), np.ones(len(by_prompt))/len(by_prompt), 5000)
        deltas = by_prompt.sub(by_prompt.original,axis=0)
        bounds = np.quantile(counts @ deltas.to_numpy()/len(by_prompt), [.025,.975],axis=0)
        pd.DataFrame(dict(delta=deltas.mean(), low=bounds[0], high=bounds[1])).to_csv(OUT/'paired.csv')
    results = history.join(pd.DataFrame.from_dict(rows, orient='index'), how='outer')
    for n in (2,3):
        results.loc[results.index.str.startswith(f'experiment_{n}_'), 'experiment'] = n
    results = results.sort_values('experiment')
    print(results.round(5).to_string())
    for col in ['full','official']:
        diff = (results[col]-results['reported_'+('cv' if col=='full' else col)]).abs()
        if diff.gt(.005).any():
            raise ValueError(f"Investigate replay discrepancy: {diff[diff.gt(.005)]}")
    results.index.name = 'key'
    results.to_csv(OUT/'scores.csv')
    paired = results.dropna(subset=['public','full'])
    tests = []
    for label, subset in [('all',paired), ('exp5_6',paired[paired.experiment>=5]), ('exp6',paired[paired.experiment==6])]:
        if len(subset)<3:
            continue
        for metric in masks:
            x, y = subset[metric], subset.public
            tests.append([label, metric,len(x),x.corr(y),x.rank().corr(y.rank()),(x-y).abs().mean()])
    report = pd.DataFrame(tests, columns=['group','metric','n','pearson','spearman','mae'])
    print(report.round(5).to_string(index=False))
    assert np.allclose(pd.DataFrame(panel_hits).mean(), results.loc[list(panel_hits),'equal_panel'])
    assert len(paired) == history.public.notna().sum(), 'Missing submission replay'
    report.to_csv(OUT/'correlation.csv',index=False)
    # Only earlier experiments determine the shift. All Exp 6 runs are held out together.
    train = paired[paired.experiment.isin([4,5]) & (paired.full >= .45)]
    test = results[results.experiment.eq(6)].copy()
    for metric in masks:
        test[metric+'_adjusted'] = test[metric] + (train.public-train[metric]).mean()
    test.to_csv(OUT/'forward.csv')
    print('Exp 6 forward MAE', test.filter(like='_adjusted').sub(test.public,axis=0).abs().mean())


if __name__ == '__main__':
    main()
