"""Fine-tune mDeBERTa trên bài người và bài Sailor2 có sẵn."""
import argparse
import random

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from . import config as C
from .io_utils import read_jsonl

MAX_LEN = 512


def random_crop(text, rng):
    """Cắt ngẫu nhiên để mô hình không học mẹo 'bài dài là AI'."""
    words = text.split()
    n = min(len(words), rng.choice((17, 35, 70, 140, 280)))
    start = rng.randint(0, len(words) - n)
    return " ".join(words[start:start + n])


@torch.no_grad()
def predict(model, tok, texts, batch=32):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(model.device)
        logits = model(**enc).logits.float()
        out += (logits[:, 1] - logits[:, 0]).cpu().tolist()
    return out


def train(rows, out_dir, model_name=C.CLASSIFIER_MODEL, epochs=3, batch=16, lr=2e-5, seed=C.SEED):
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
            enc = tok([random_crop(r["text"], rng) for r in chunk], return_tensors="pt", padding=True,
                      truncation=True, max_length=MAX_LEN).to(device)
            loss = model(**enc, labels=torch.tensor([r["label"] for r in chunk], device=device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item() * len(chunk)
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="chỉ dùng N dòng đầu mỗi tập để thử")
    p.add_argument("--epochs", type=int, default=3)
    a = p.parse_args()
    rows = read_jsonl(a.data)
    if a.limit:
        rows = [r for s in ("train", "valid") for r in [x for x in rows if x["split"] == s][:a.limit]]
    train(rows, a.out, epochs=a.epochs)


if __name__ == "__main__":
    main()
