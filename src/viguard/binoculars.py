"""Binoculars (Hans et al., 2024) với cặp PhoGPT, theo VietBinoculars."""
from pathlib import Path

import torch

from . import config as C


def checkpoint_tensors(name, keys):
    """Đọc riêng một số tensor trong checkpoint (thư mục trên máy hoặc kho Hugging Face)."""
    from huggingface_hub import hf_hub_download, list_repo_files

    local = Path(name).is_dir()
    files = [f.name for f in Path(name).iterdir()] if local else list_repo_files(name)
    weights = [f for f in files if f.endswith(".safetensors")]
    weights = weights or [f for f in files if f.startswith("pytorch_model") and f.endswith(".bin")]
    found = {}
    for f in weights:
        path = str(Path(name) / f) if local else hf_hub_download(name, f)
        if f.endswith(".safetensors"):
            from safetensors import safe_open
            with safe_open(path, "pt") as h:
                found.update({k: h.get_tensor(k) for k in h.keys() if k in keys})
        else:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            found.update({k: v.clone() for k, v in state.items() if k in keys})
    return found


def load_lm(name, device, dtype=torch.float16):
    """Nạp mô hình bằng bản cài sẵn trong transformers, không chạy code tải về từ kho.

    Bản MPT của transformers không có bias, còn PhoGPT thì có. Nếu không nạp lại,
    toàn bộ bias bị bỏ qua mà không báo lỗi và mô hình cho kết quả vô nghĩa.
    """
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, output_loading_info=True)
    extra = set(info["unexpected_keys"])
    if extra:
        found = checkpoint_tensors(name, extra)
        if set(found) != extra or not all(k.endswith(".bias") for k in extra):
            raise RuntimeError(f"{name}: không nạp được {sorted(extra)[:5]}")
        for k, v in found.items():
            model.get_submodule(k[:-len(".bias")]).bias = torch.nn.Parameter(v.to(dtype), requires_grad=False)
        print(f"{name}: nạp lại {len(found)} bias", flush=True)
    return model.to(device).eval()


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
        if not (torch.isfinite(c_nll).all() and torch.isfinite(c_x).all()):
            raise ValueError("Binoculars ra NaN/inf, kiểm tra kiểu số và cách nạp mô hình")
        out = {}
        for n, cut in cuts.items():
            k = sum(e <= cut for e in ends) - 1
            if k >= 2:
                out[n] = {"binoculars": -float(c_nll[k - 1] / c_x[k - 1])}
        return out
