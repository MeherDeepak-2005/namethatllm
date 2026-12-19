"""Colab L4 only. Restore the GitHub CSV with scripts/training_csv.py restore first."""
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score
from tokenizers import Tokenizer


def byte_features(ids):
    # Reverse Qwen byte-level alphabet without lossy Unicode decoding.
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    reverse = {chr(b): b for b in alphabet}
    reverse.update({chr(256+i): b for i, b in enumerate(b for b in range(256) if b not in alphabet)})
    tok = Tokenizer.from_pretrained('Qwen/Qwen2.5-7B')
    rows = []
    for i in ids.tolist():
        word = tok.id_to_token(i)
        data = bytes(reverse[c] for c in word) if all(c in reverse for c in word) else word.encode()
        grams = [1 + zlib.crc32(data[j:j+n]) % 65535
                 for n in (2, 3) for j in range(len(data)-n+1)]
        rows.append((grams or [1 + zlib.crc32(data) % 65535])[:8])
    return torch.tensor([r + [0]*(8-len(r)) for r in rows])


class Style(nn.Module):
    def __init__(self, grams, classes, limit):
        super().__init__()
        self.register_buffer('grams', grams)
        self.token = nn.Embedding(len(grams), 640)
        self.pair = nn.Embedding(262144, 96)
        self.byte = nn.Embedding(65536, 32, padding_idx=0)
        self.norm = nn.LayerNorm(768)
        self.qkv = nn.Linear(768, 2304, bias=False)
        self.out = nn.Linear(768, 768, bias=False)
        self.pool = nn.Linear(1536, 768, bias=False)
        self.head = nn.Linear(768, classes, bias=False)
        phase = torch.outer(torch.arange(limit), 10000. ** (-torch.arange(16)/16))
        self.register_buffer('cos', phase.cos().bfloat16(), persistent=False)
        self.register_buffer('sin', phase.sin().bfloat16(), persistent=False)

    def rotate(self, x):
        c, s = self.cos[:x.size(2)], self.sin[:x.size(2)]
        a, b, rest = x.split((16, 16, 32), -1)
        return torch.cat((a*c-b*s, b*c+a*s, rest), -1)

    def forward(self, ids, valid, byte_cache=None):
        prev = F.pad(ids[:, :-1], (1, 0), value=len(self.grams))
        pairs = ((prev * 1000003) ^ (ids * 9176 + 13)) % 262144
        g = self.grams[ids] if byte_cache is None else None
        byte = (self.byte(g).sum(2) / g.ne(0).sum(2, keepdim=True).sqrt()
                if g is not None else byte_cache[ids])
        x = torch.cat([self.token(ids), self.pair(pairs), byte], -1).bfloat16()
        q, k, v = self.qkv(self.norm(x)).view(*ids.shape, 3, 12, 64).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(self.rotate(q), self.rotate(k), v,
                                           attn_mask=valid[:, None, None, :])
        x = (x + self.out(h.transpose(1, 2).reshape_as(x))).float()
        mask = valid.unsqueeze(-1)
        count = mask.sum(1)
        mean = (x*mask).sum(1)/count
        std = (((x.square()*mask).sum(1)/count-mean.square()).clamp_min(0)+1e-5).sqrt()
        return F.normalize(mean + self.pool(torch.cat([mean, std], 1)).float())


class Split:
    def __init__(self, csr):
        self.offset = csr['offsets'].cuda()
        self.length = np.diff(csr['offsets'].numpy())
        self.ids = csr['flat_ids'].cuda().long()
        self.y = csr['labels'].cuda()
        self.group = csr['prompt_gids'].cuda()
        self.positions = torch.arange(int(self.length.max()), device='cuda')
        self.order = self.length.argsort()
        self.groups = []
        order = csr['prompt_gids'].numpy().argsort()
        for rows in np.split(order, np.where(np.diff(csr['prompt_gids'].numpy()[order]))[0]+1):
            self.groups.extend(np.array_split(rows, int(np.ceil(len(rows)/32))))

    def batches(self, train=False):
        if train:
            np.random.shuffle(self.groups)
            order = np.concatenate(self.groups)
        else:
            order = self.order
        start = 0
        while start < len(order):
            size = min(128 if train else 512, len(order)-start)
            while size > 1 and size*self.length[order[start:start+size]].max() > (32768 if train else 65536):
                size //= 2
            rows = order[start:start+size]
            start += size
            i = torch.as_tensor(rows, device='cuda')
            pos = self.positions[:int(self.length[rows].max())]
            index = self.offset[i,None] + pos
            valid = index < self.offset[i+1,None]
            yield i, self.ids[index.masked_fill(~valid, 0)], valid


def objective(net, z, y, group):
    score = z @ F.normalize(net.head.weight).T
    loss = F.cross_entropy(20*(score - .2*F.one_hot(y, net.head.out_features)), y)
    same = group[:, None] == group
    positive = (y[:, None] == y) & ~same
    negative = same & (y[:, None] != y)
    logits = z @ z.T / .1
    denominator = logits.masked_fill(~(positive | negative), -1e4).logsumexp(1)
    count = positive.sum(1)
    usable = (count > 0) & negative.any(1)
    contrast = denominator - (logits*positive).sum(1)/count.clamp_min(1)
    return loss + .15*(contrast*usable).sum()/usable.sum().clamp_min(1)


@torch.inference_mode()
def evaluate(net, train, val, official):
    net.eval()
    g = net.grams
    byte = net.byte(g).sum(1)/g.ne(0).sum(1, keepdim=True).sqrt()
    def encode(split):
        result = torch.empty(len(split.y), 768, device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for i, ids, valid in split.batches():
                result[i] = net(ids, valid, byte)
        return result

    sums = torch.zeros_like(net.head.weight)
    sums.index_add_(0, train.y, encode(train))
    centers = F.normalize(sums)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    pred = (encode(val) @ centers.T).argmax(1).cpu().numpy()
    elapsed = time.perf_counter()-start
    metrics = dict(passages_s=len(pred)/elapsed, inference_peak_GiB=torch.cuda.max_memory_allocated()/2**30)
    for name, split, p in [('val', val, pred), ('official_val', official, None)]:
        if split is None:
            continue
        if p is None:
            p = (encode(split) @ centers.T).argmax(1).cpu().numpy()
        y = split.y.cpu().numpy()
        metrics[name+'_accuracy'] = float((p == y).mean())
        metrics[name+'_macro_f1'] = float(f1_score(y, p, average='macro'))
    return metrics


def main():
    import sys
    import subprocess
    assert Path('/content').is_dir() and 'L4' in torch.cuda.get_device_name()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiment_4'))
    import experiment_4 as base
    sha = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    torch.manual_seed(42)
    np.random.seed(42)
    data = base.load_or_build_passage_cache('prompt_group', .2, 42, True)
    train, val = Split(data['train_csr']), Split(data['val_csr'])
    official = Split(data['official_val_csr']) if data.get('official_val_csr') else None
    limit = max(int(s.length.max()) for s in (train, val, official) if s is not None)
    grams = byte_features(data['active_token_ids'])
    net = Style(grams, len(data['models']), limit).cuda()
    muon = torch.optim.Muon([net.qkv.weight, net.out.weight, net.pool.weight], lr=.003)
    adam = torch.optim.AdamW([
        dict(params=[net.token.weight], lr=.001),
        dict(params=[net.byte.weight, net.pair.weight], lr=.003),
        dict(params=list(net.norm.parameters()) + list(net.head.parameters()), lr=.0015),
    ], fused=True)
    best, stale = -1, 0
    for epoch in range(1, 11):
        net.train()
        torch.cuda.reset_peak_memory_stats()
        total = torch.zeros((), device='cuda')
        pending = seen = 0
        for i, ids, valid in train.batches(True):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = net(ids, valid)
            loss = objective(net, z, train.y[i], train.group[i])
            (loss*len(i)/1024).backward()
            total += loss.detach()*len(i)
            pending += len(i)
            seen += len(i)
            if pending >= 1024 or seen == len(train.y):
                nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                muon.step()
                adam.step()
                net.zero_grad(set_to_none=True)
                pending = 0
        record = dict(epoch=epoch, sha=sha, loss=total.item()/seen,
                      train_peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        record.update(evaluate(net, train, val, official))
        print(json.dumps(record), flush=True)
        with open('/content/epochs.jsonl','a') as stream:
            print(json.dumps(record), file=stream)
        if record['val_macro_f1'] > best:
            best, stale = record['val_macro_f1'], 0
            torch.save(dict(state=net.state_dict(), models=data['models'], metrics=record,
                            active_token_ids=data['active_token_ids']), '/content/style13.pt')
        else:
            stale += 1
            if stale >= 3:
                break


if __name__ == '__main__':
    main()
