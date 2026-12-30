"""Watermark xanh/đỏ và hai cách phát hiện: KGW và EWD.

Viết lại gọn theo Kirchenbauer et al. (2023), Lu et al. (2024) và mã MarkLLM
(Apache-2.0, https://github.com/THU-BPM/MarkLLM). KGW và EWD sinh văn bản cùng
một cách (cộng delta vào token xanh), chỉ khác ở bước phát hiện: EWD đặt trọng số
theo entropy. Vì vậy chỉ cần MỘT bản văn bản có watermark cho cả hai.

Khác MarkLLM: danh sách xanh luôn tạo trên CPU, nên sinh ở GPU và phát hiện ở
CPU vẫn khớp nhau. Không dùng lẫn với văn bản do MarkLLM sinh.
"""
import math
from collections import OrderedDict

import torch
from transformers import LogitsProcessor

from . import config as C


class GreenList:
    def __init__(self, vocab_size, gamma=C.WM_GAMMA, key=C.WM_KEY, cache=4000):
        self.vocab_size, self.gamma, self.key = vocab_size, gamma, key
        self._cache, self._max = OrderedDict(), cache

    def mask(self, prev):
        """Mặt nạ bool các token xanh, xác định bởi token đứng trước."""
        prev = int(prev)
        if prev in self._cache:
            self._cache.move_to_end(prev)
            return self._cache[prev]
        g = torch.Generator(device="cpu").manual_seed(self.key * (prev + 1))
        perm = torch.randperm(self.vocab_size, generator=g)
        m = torch.zeros(self.vocab_size, dtype=torch.bool)
        m[perm[:int(self.vocab_size * self.gamma)]] = True
        self._cache[prev] = m
        if len(self._cache) > self._max:
            self._cache.popitem(last=False)
        return m

    def flags(self, ids):
        """1/0 cho từng token kể từ token thứ hai."""
        return torch.tensor([float(self.mask(ids[i - 1])[ids[i]]) for i in range(1, len(ids))])


class WatermarkProcessor(LogitsProcessor):
    def __init__(self, green, delta=C.WM_DELTA):
        self.green, self.delta = green, delta

    def __call__(self, input_ids, scores):
        m = torch.stack([self.green.mask(p) for p in input_ids[:, -1].tolist()])
        return scores + self.delta * m.to(scores.device, dtype=scores.dtype)


def z_score(flags, gamma, weights=None):
    if len(flags) == 0:
        return 0.0
    w = torch.ones_like(flags) if weights is None else weights
    denom = math.sqrt(float((w * w).sum()) * gamma * (1 - gamma))
    return float((w * (flags - gamma)).sum()) / denom if denom > 0 else 0.0


@torch.no_grad()
def spike_entropy(model, ids, gamma=C.WM_GAMMA, delta=C.WM_DELTA):
    """Spike entropy tại từng vị trí dự đoán, dùng làm trọng số EWD."""
    a = math.exp(delta)
    z = (1 - gamma) * (a - 1) / (1 - gamma + a * gamma)
    x = torch.tensor([ids], device=model.device)
    p = torch.softmax(model(x).logits[0, :-1].float(), -1)
    return (p / (1 + z * p)).sum(-1).cpu()


def score_text(text, cuts, tok, green, model=None):
    """Chấm mọi độ dài chỉ với một lần chạy mô hình."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, ends = enc["input_ids"], [e for _, e in enc["offset_mapping"]]
    flags = green.flags(ids)
    ent = spike_entropy(model, ids) if model is not None and len(ids) > 1 else None
    out = {}
    for n, cut in cuts.items():
        k = max(0, sum(e <= cut for e in ends) - 1)
        out[n] = {"kgw": z_score(flags[:k], green.gamma)}
        if ent is not None:
            w = ent[:k] - ent[:k].min() if k else ent[:0]
            out[n]["ewd"] = z_score(flags[:k], green.gamma, w)
    return out
