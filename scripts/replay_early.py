"""Replay experiments 2-5. Experiment 2 is external-only, without an official holdout."""
from replay_validation import ROOT, OUT, Tokenizer, torch, np, pd, F, sys


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    base = ROOT/'kaggle_submission'
    val = pd.read_csv(OUT/'rows.csv.gz', keep_default_na=False)
    tok = Tokenizer.from_file(str(base/'rope_dwk3_eca_dataset/tokenizer.json'))

    def encode(series):
        for start in range(0, len(series), 2048):
            for e in tok.encode_batch(series.iloc[start:start+2048].tolist()):
                yield torch.tensor(e.ids)

    tokens = list(encode(val.text))
    ids = torch.cat(tokens)
    lengths = torch.tensor(list(map(len, tokens)))
    offsets = lengths.cumsum(0) - lengths
    cache = torch.load(next((ROOT/'models/experiment_4/.cache').glob('*vf0p200_s42.pt')), weights_only=False, map_location='cpu')
    official = pd.read_csv(ROOT/'data/train.csv')
    official_tokens = list(encode(official.text))
    official_ids = torch.cat(official_tokens)
    lens = torch.tensor(list(map(len, official_tokens)))
    paths = sorted((base/'corr_dataset').glob('*.pt')) + list((base/'dataset').glob('*.pt'))
    for exp in [3, 2]:
        paths.extend(sorted((ROOT/f'models/experiment_{exp}').glob('*embedder.pt')))
    paths.extend((base/'bilstm_med256_dataset').glob('*.pt'))
    for p in paths:
        d = torch.load(p, map_location='cpu', weights_only=False)
        labels = np.array(d['models'])
        key = p.stem.removeprefix('exp4_')
        if 'state_dict' in d:
            key = p.parent.name+'_'+key.split('_prompt')[0].removesuffix('_embedder')
            w = d['state_dict']['weight'].float()
            if 'experiment_3' in key:
                assert d['split_seed'] == 42 and d['models'] == cache['models']
                centers = cache['train_weights'].float() @ w[cache['active_token_ids']]
            else:
                x = F.embedding_bag(official_ids, w, lens.cumsum(0)-lens, mode='mean')
                centers = torch.stack([x[torch.tensor((official.model == label).values)].mean(0) for label in labels])
        else:
            w = d['weight'].float()
            centers = d['train_centroids'].float()
        if 'lstm_config' in d:
            sys.path.insert(0, str(ROOT/'experiments/experiment_5'))
            from extension_lstm_experiment import ResidualLSTMBlock
            net = ResidualLSTMBlock(768, 256, 256, 1, True, .1)
            net.load_state_dict(d['lstm_state_dict'])
            net.eval()
            h = torch.empty(len(tokens), 768)
            for idx in lengths.argsort().split(128):
                batch = torch.nn.utils.rnn.pad_sequence([tokens[i] for i in idx], batch_first=True)
                mask = (torch.arange(batch.size(1)) < lengths[idx, None]).unsqueeze(-1).float()
                h[idx] = net(w[batch], mask, lengths[idx]).sum(1)/lengths[idx, None]
        elif 'gem_p' in d:
            power = float(d['gem_p'])
            cfg = d['gem_config']
            wp = w*(w.square()+cfg['eps_pow']**2).pow((power-1)/2)
            m = F.embedding_bag(ids, wp, offsets, mode='mean')
            h = m*(m.square()+cfg['eps_root']**2).pow((1/power-1)/2)
        else:
            h = F.embedding_bag(ids, w, offsets, mode='mean')
        pred = labels[(F.normalize(h) @ F.normalize(centers).T).argmax(1).numpy()]
        if 'experiment_2' in key:
            pred[val.is_official.astype(bool)] = ''
        np.save(OUT/(key+'.npy'), pred)
        ok = pred != ''
        print(key, (pred[ok] == val.model[ok]).groupby(val.model[ok]).mean().mean(), flush=True)


if __name__ == '__main__':
    main()
