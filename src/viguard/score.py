"""Chấm điểm một bảng văn bản bằng một bộ phát hiện. Chạy lại sẽ bỏ qua bài đã xong."""
import argparse
import glob
import time

import torch

from . import config as C
from .io_utils import append_jsonl, read_jsonl, resume


def load_detector(name, checkpoint=None):
    if name == "watermark":
        from .binoculars import load_lm
        from .data import load_tokenizer
        from .watermark import GreenList, score_text

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model = load_lm(C.GEN_MODEL, device, torch.float16 if device != "cpu" else torch.float32)
        tok, green = load_tokenizer(), GreenList(model.config.vocab_size)
        return lambda text, cuts: score_text(text, cuts, tok, green, model)
    if name == "binoculars":
        from .binoculars import Binoculars

        return Binoculars.load().score_text
    if name == "mdeberta":
        from .classifier import Classifier

        return Classifier(checkpoint).score_text
    raise ValueError(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--texts", nargs="+", required=True, help="một hoặc nhiều file, dùng được dấu *")
    p.add_argument("--out", required=True)
    p.add_argument("--detector", required=True, choices=("watermark", "binoculars", "mdeberta"))
    p.add_argument("--checkpoint", default=None, help="thư mục mDeBERTa đã fine-tune")
    p.add_argument("--shard", type=int, default=None)
    a = p.parse_args()
    if a.detector == "mdeberta" and not a.checkpoint:
        p.error("mdeberta cần --checkpoint")
    files = [f for pat in a.texts for f in sorted(glob.glob(pat))]
    if not files:
        p.error("không thấy file văn bản nào")
    done = resume(a.out, ("uid",))
    rows = [r for f in files for r in read_jsonl(f) if not r.get("reuse_of") and (r["uid"],) not in done
            and (a.shard is None or r["shard"] == a.shard)]
    print(f"{a.detector}: còn {len(rows)} bài", flush=True)
    if not rows:
        return
    score = load_detector(a.detector, a.checkpoint)
    start, buf = time.time(), []
    for i, r in enumerate(rows, 1):
        buf.append({"uid": r["uid"], "scores": score(r["text"], r["cuts"])})
        if len(buf) == 50 or i == len(rows):
            append_jsonl(a.out, buf)
            buf = []
            print(f"{i}/{len(rows)} | {i / (time.time() - start):.2f} bài/giây", flush=True)


if __name__ == "__main__":
    main()
