"""Replay exported DW-k3 CosFace bundles on the original seed-42 validation rows."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/experiment_4'))
from experiment_4 import build_prompt_grouped_split

OUT = ROOT / 'plots/lb_validation'
BUNDLES = dict(dw='conv1d_dwk3', eca='conv1d_eca', rope='rope_dwk3',
               original='rope_dwk3_eca', ldam='rope_dwk3_eca_ldam',
               bf16='rope_dwk3_eca_bf16opt')


@torch.inference_mode()
def scores(bundle, tokens):
    w = bundle['weight'].float()
    centers = (bundle['score_matrix'].float() if 'score_matrix' in bundle else F.normalize(bundle['train_centroids'].float()))
    state = bundle['conv1d_state_dict']
    k = state['conv.weight'].float()[:, 0].T
    bias = state['conv.bias'].float()
    lengths = np.array(list(map(len, tokens)))
    assert lengths.min() > 0 and k.shape == (3, w.size(1))
    order = lengths.argsort()
    result = np.empty((len(tokens), 18), dtype=np.float32)
    if 'rope_config' in bundle:
        cfg = bundle['rope_config']
        assert cfg['layout'] == 'interleaved'
        freq = 1 / (cfg['base'] ** (torch.arange(0, 768, 2).float() / 768))
        angles = torch.outer(torch.arange(int(lengths.max())).float(), freq)
        cos, sin = angles.cos(), angles.sin()
    for start in range(0, len(tokens), 32):
        idx = order[start:start+32]
        ids = torch.nn.utils.rnn.pad_sequence([tokens[i] for i in idx], batch_first=True)
        n = ids.size(1)
        lens = torch.tensor(lengths[idx])[:, None]
        mask = (torch.arange(n) < lens).unsqueeze(-1)
        x = w[ids]
        if 'rope_config' in bundle:
            a, b = x[..., ::2], x[..., 1::2]
            x = torch.stack((a*cos[:n]-b*sin[:n], a*sin[:n]+b*cos[:n]), -1).flatten(2)
        x *= mask
        h = torch.addcmul(bias, x, k[1])
        h[:, 1:].addcmul_(x[:, :-1], k[0])
        h[:, :-1].addcmul_(x[:, 1:], k[2])
        g = (F.gelu(h)*mask).sum(1) / lens
        if 'eca.conv.weight' in state:
            gate = F.conv1d(g[:, None], state['eca.conv.weight'].float(), padding=state['eca.conv.weight'].size(-1)//2)
            g *= gate[:, 0].sigmoid() * bundle.get('gate_scale', 1)
        result[idx] = (F.normalize(x.sum(1)/lens + g) @ centers.T).numpy()
    if bundle.get('score_bias') is not None:
        result += bundle['score_bias'].numpy()
    return result


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(ROOT/'aggregated_train.csv', keep_default_na=False)
    tr, va, off = build_prompt_grouped_split(df, 'prompt_group', .2, 42)
    assert (tr.sum(), va.sum(), off.sum()) == (296947, 68605, 539)
    val = df[va].copy()
    clean = lambda s: s.str.lower().str.replace(r'\W+', '', regex=True)
    train_texts = set(clean(df.text[tr]))
    val['overlap'] = clean(val.text).isin(train_texts)
    val.to_csv(OUT/'rows.csv.gz', index=False)
    base = ROOT/'kaggle_submission'
    tokenizer = Tokenizer.from_file(str(base/'rope_dwk3_eca_dataset/tokenizer.json'))
    tokens = []
    for start in range(0, len(val), 2048):
        tokens.extend(torch.tensor(e.ids) for e in tokenizer.encode_batch(val.text.iloc[start:start+2048].tolist()))
    BUNDLES['etf'] = 'conv1d_dwk3'
    for name, folder in BUNDLES.items():
        path = next((base/(folder+'_dataset')).glob('etf*.pt' if name == 'etf' else 'cosface*.pt'))
        bundle = torch.load(path, weights_only=False, map_location='cpu')
        labels = np.array(bundle['models'])
        logits = scores(bundle, tokens)
        def save(key, values):
            pred = labels[values.argmax(1)]
            print(key, (pred == val.model).groupby(val.model).mean().mean(), flush=True)
            np.save(OUT/(key+'.npy'), pred)
        save(name, logits)
        if name == 'original':
            counts = df.model[tr].value_counts().loc[labels].to_numpy()
            save('prior', logits - .015*np.log(counts/counts.sum()))


if __name__ == '__main__':
    main()
