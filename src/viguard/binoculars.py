"""Binoculars (Hans et al., 2024) với cặp PhoGPT, theo VietBinoculars."""
import torch

from . import config as C


def load_lm(name, device, dtype=torch.float16):
    from transformers import AutoModelForCausalLM

    # Dùng bản cài sẵn trong transformers, không chạy code tải về từ kho mô hình
    return AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device).eval()


class Binoculars:
    def __init__(self, tok, observer, performer):
        self.tok, self.obs, self.perf = tok, observer, performer

    @classmethod
    def load(cls, observer=C.OBSERVER_MODEL, performer=C.PERFORMER_MODEL):
        from transformers import AutoTokenizer

        n = torch.cuda.device_count()
        d0 = "cuda:0" if n else "cpu"
        d1 = "cuda:1" if n > 1 else d0
        dtype = torch.float16 if n else torch.float32
        return cls(AutoTokenizer.from_pretrained(observer), load_lm(observer, d0, dtype), load_lm(performer, d1, dtype))

    @torch.no_grad()
    def score_text(self, text, cuts):
        """Điểm đã ĐỔI DẤU: càng cao càng giống AI."""
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, ends = enc["input_ids"], [e for _, e in enc["offset_mapping"]]
        if len(ids) < 3:
            return {}
        x = torch.tensor([ids])
        q = self.perf(x.to(self.perf.device)).logits[0, :-1].float()
        logq = torch.log_softmax(q, -1)
        p = torch.softmax(self.obs(x.to(self.obs.device)).logits[0, :-1].float(), -1).to(logq.device)
        nll = -logq.gather(-1, x[0, 1:, None].to(logq.device))[:, 0]
        xent = -(p * logq).sum(-1)
        c_nll, c_x = nll.cumsum(0).cpu(), xent.cumsum(0).cpu()
        out = {}
        for n, cut in cuts.items():
            k = sum(e <= cut for e in ends) - 1
            if k >= 2:
                out[n] = {"binoculars": -float(c_nll[k - 1] / c_x[k - 1])}
        return out
