"""Fine-tune mDeBERTa trên bài người và bài Sailor2 có sẵn."""
import argparse
import glob
import json
import math
import random
from pathlib import Path

import torch

if not hasattr(torch.jit, "script"):
    # torch mới bỏ hàm này nhưng DeBERTa trong transformers 4.x còn gọi; nó chỉ để tăng tốc
    torch.jit.script = lambda f, *args, **kwargs: f

from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from . import config as C
from .io_utils import read_jsonl

MAX_LEN = 512
WORDS = (17, 35, 70, 140, 280)  # xấp xỉ 25/50/100/200/400 token Qwen


def random_crop(text, rng):
    """Cắt ngẫu nhiên để mô hình không học mẹo 'bài dài là AI'."""
    words = text.split()
    n = min(len(words), rng.choice(WORDS))
    start = rng.randint(0, len(words) - n)
    return " ".join(words[start:start + n])


@torch.no_grad()
def predict(model, tok, texts, batch=16):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(model.device)
        logits = model(**enc).logits.float()
        out += (logits[:, 1] - logits[:, 0]).cpu().tolist()
    return out


def train(rows, out_dir, model_name=C.CLASSIFIER_MODEL, epochs=3, batch=16, micro=4, lr=2e-5, seed=C.SEED):
    from sklearn.metrics import roc_auc_score

    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    # Giữ float32: mDeBERTa hay ra NaN khi dùng fp16
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).float().to(device)
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "valid"]
    va_texts = [random_crop(r["text"], random.Random(seed + i // 2)) for i, r in enumerate(va)]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * -(-len(tr) // batch)
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    best = -1.0
    for ep in range(epochs):
        model.train()
        rng.shuffle(tr)
        total = 0.0
        for i in range(0, len(tr), batch):
            chunk = tr[i:i + batch]
            for j in range(0, len(chunk), micro):  # cộng dồn gradient, T4 không đủ bộ nhớ cho cả lô
                part = chunk[j:j + micro]
                enc = tok([random_crop(r["text"], rng) for r in part], return_tensors="pt", padding=True,
                          truncation=True, max_length=MAX_LEN).to(device)
                loss = model(**enc, labels=torch.tensor([r["label"] for r in part], device=device)).loss
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"loss = {loss.item()} ở epoch {ep + 1}, bước {i // batch}")
                (loss * len(part) / len(chunk)).backward()
                total += loss.item() * len(part)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        model.eval()
        auc = roc_auc_score([r["label"] for r in va], predict(model, tok, va_texts))
        print(f"epoch {ep + 1}: loss {total / len(tr):.4f} | AUROC valid {auc:.4f}", flush=True)
        if auc > best:
            best = auc
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
    return best


class Classifier:
    def __init__(self, path):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).float().to(device).eval()

    def score_text(self, text, cuts):
        s = predict(self.model, self.tok, [text[:c] for c in cuts.values()])
        return {n: {"mdeberta": v} for n, v in zip(cuts, s)}


def report(path, rows, docs=(), gens=()):
    """Nạp lại trọng số đã lưu rồi đo AUROC. Chỉ dùng tập valid và dev, không đụng tới test."""
    from sklearn.metrics import roc_auc_score

    clf = Classifier(path)
    va = [r for r in rows if r["split"] == "valid"]
    res = {"valid_sailor2": {}}
    for n in WORDS:
        keep = [r for r in va if len(r["text"].split()) >= n]
        s = predict(clf.model, clf.tok, [" ".join(r["text"].split()[:n]) for r in keep])
        res["valid_sailor2"][f"{n} từ"] = round(float(roc_auc_score([r["label"] for r in keep], s)), 4)
    dev_gens = {d["doc_id"] for d in docs if d["split"] == "dev"} & {g["doc_id"] for g in gens}
    if dev_gens:
        from .data import load_tokenizer
        from .texts import clean_rows

        table, _ = clean_rows([d for d in docs if d["doc_id"] in dev_gens],
                              [g for g in gens if g["doc_id"] in dev_gens], load_tokenizer())
        scored = [(r["version"], clf.score_text(r["text"], r["cuts"])) for r in table]
        res["dev_qwen"] = {"số bài gốc": len(dev_gens)}
        for v in ("U", "W"):
            for n in map(str, C.LENGTHS):
                h = [x[n]["mdeberta"] for k, x in scored if k == "H" and n in x]
                a = [x[n]["mdeberta"] for k, x in scored if k == v and n in x]
                res["dev_qwen"][f"H-{v} {n} token"] = round(float(roc_auc_score([0] * len(h) + [1] * len(a), h + a)), 4)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="chỉ dùng N dòng đầu mỗi tập để thử")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--docs", default=None, help="docs.jsonl, để đo thêm trên bài Qwen thuộc tập dev")
    p.add_argument("--gen", nargs="*", default=[], help="các file gen_*.jsonl, dùng được dấu *")
    a = p.parse_args()
    rows = read_jsonl(a.data)
    if a.limit:
        rows = [r for s in ("train", "valid") for r in [x for x in rows if x["split"] == s][:a.limit]]
    train(rows, a.out, epochs=a.epochs)
    # Lưu fp16 cho nhẹ một nửa; lúc chấm vẫn đổi về float32
    AutoModelForSequenceClassification.from_pretrained(a.out).half().save_pretrained(a.out)
    gens = [g for pat in a.gen for f in sorted(glob.glob(pat)) for g in read_jsonl(f)]
    res = report(a.out, rows, read_jsonl(a.docs) if a.docs else [], gens)
    Path(a.out, "report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
