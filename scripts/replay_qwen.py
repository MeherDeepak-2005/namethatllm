"""Replay Qwen4 using the exported byte-pair ranks and pretokenization regex."""
import base64
import json
from functools import lru_cache
from tokenizers import Regex, pre_tokenizers
from replay_validation import ROOT, OUT, np, pd, torch, scores


def main():
    torch.set_num_threads(3)
    folder = ROOT/'kaggle_submission/qwen4_eca_dataset'
    cfg = json.loads((folder/'tokenizer_config.json').read_text())
    splitter = pre_tokenizers.Split(Regex(cfg['pretokenize_regex']), behavior='isolated')
    ranks = {base64.b64decode(k): int(v) for k,v in
             (line.split() for line in (folder/'tiktoken.model').read_bytes().splitlines() if line.strip())}
    d = torch.load(next(folder.glob('*.pt')), weights_only=False, map_location='cpu')
    lookup = dict(zip(d['active_token_ids'].tolist(), range(len(d['active_token_ids']))))
    d['weight'] = torch.nn.functional.pad(d['active_weight'], (0,0,0,1))
    d['gate_scale'] = 2

    @lru_cache(maxsize=200000)
    def encode(piece):
        b = piece.encode()
        parts = [b] if b in ranks else [b[i:i+1] for i in range(len(b))]
        while len(parts) > 1:
            rank, i = min((ranks.get(a+c, np.inf), j)
                          for j,(a,c) in enumerate(zip(parts,parts[1:])))
            if rank == np.inf:
                break
            parts[i:i+2] = [parts[i]+parts[i+1]]
        return tuple(lookup.get(ranks[t], len(lookup)) for t in parts)

    val = pd.read_csv(OUT/'rows.csv.gz', keep_default_na=False)
    tokens = [torch.tensor([i for piece,_ in splitter.pre_tokenize_str(s) for i in encode(piece)])
              for s in val.text]
    pred = np.array(d['models'])[scores(d, tokens).argmax(1)]
    print((pred == val.model).groupby(val.model).mean().mean())
    np.save(OUT/'qwen.npy', pred)


if __name__ == '__main__':
    main()
