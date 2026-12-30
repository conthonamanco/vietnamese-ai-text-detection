"""Tải, lọc, chia dữ liệu. Chia tập theo bài gốc TRƯỚC khi sinh văn bản."""
import argparse
import hashlib
import json
import random

from . import config as C
from .io_utils import read_jsonl, write_jsonl
from .textnorm import clean, quality_issue


def load_tokenizer(name=C.GEN_MODEL):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def token_ends(text, tok):
    """Vị trí ký tự kết thúc của từng token."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return [e for _, e in enc["offset_mapping"]]


def word_cut(text, end):
    """Lùi về cuối từ gần nhất để không cắt đôi một từ."""
    if end >= len(text) or text[end].isspace():
        return end
    space = text.rfind(" ", 0, end)
    return space if space > 0 else end


def length_cuts(text, tok, lengths=C.LENGTHS):
    """{số token: vị trí ký tự}. Bài ngắn hơn mức nào thì không có mức đó."""
    ends = token_ends(text, tok)
    return {str(n): word_cut(text, ends[n - 1]) for n in lengths if len(ends) >= n}


def split_prompt(text, tok, n_prompt=C.PROMPT_TOKENS, n_rest=C.NEW_TOKENS):
    """Tách phần gợi ý khỏi phần được chấm. Trả None nếu bài quá ngắn."""
    ends = token_ends(text, tok)
    if len(ends) < n_prompt + n_rest + 5:
        return None
    cut = word_cut(text, ends[n_prompt - 1])
    prompt, rest = text[:cut].strip(), text[cut:].strip()
    return (prompt, rest) if len(token_ends(rest, tok)) >= n_rest else None


def _digest(text):
    return hashlib.sha256(" ".join(text.lower().split())[:300].encode()).hexdigest()


def news_rows(filename):
    """Đọc parquet trực tiếp: tên cột bài AI khác nhau giữa các file."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_parquet(hf_hub_download(C.NEWS_REPO, filename, repo_type="dataset"))
    gen = next(c for c in df.columns if c.endswith("generated_text"))
    for r in df.itertuples(index=False):
        d = dict(zip(df.columns, r))
        yield d["id"], d["text"] or "", d["user_prompt"] or "", d[gen] or ""


def build_docs(rows, tok, seen, plan=None, seed=C.SEED):
    """rows: (id, text, ...). Trả về danh sách bài gốc đã chia tập và shard."""
    human = (plan or {}).get("human", C.HUMAN)
    base = (plan or {}).get("base", C.AI_BASE)
    extra = (plan or {}).get("extra", C.AI_EXTRA)
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    need, docs = sum(human.values()), []
    for rid, text, *_ in rows:
        if len(docs) == need:
            break
        text = clean(text)
        key = _digest(text)
        if key in seen or quality_issue(text):
            continue
        parts = split_prompt(text, tok)
        if parts is None:
            continue
        seen.add(key)
        docs.append({"doc_id": str(rid), "prompt": parts[0], "human_text": parts[1]})
    if len(docs) < need:
        raise RuntimeError(f"Chỉ có {len(docs)}/{need} bài đạt yêu cầu")
    out, i = [], 0
    for split, n in human.items():
        for j, d in enumerate(docs[i:i + n]):
            tier = "base" if j < base[split] else "extra" if j < base[split] + extra[split] else "human_only"
            out.append({**d, "split": split, "tier": tier, "shard": j % C.N_SHARDS})
        i += n
    return out


def build_classifier(rows, seen, n_docs=2000, seed=C.SEED):
    """Bài người và bài Sailor2 để fine-tune mDeBERTa, tách hẳn khỏi docs."""
    rows = list(rows)
    random.Random(seed + 1).shuffle(rows)
    out = []
    for rid, text, prompt, gen in rows:
        if len(out) == 2 * n_docs:
            break
        key = _digest(clean(text))
        if key in seen:
            continue
        human = clean(text[len(prompt):] if text.startswith(prompt) else text)
        ai = clean(gen)
        if quality_issue(human) or quality_issue(ai):
            continue
        seen.add(key)
        split = "valid" if len(out) >= 2 * int(n_docs * 0.9) else "train"
        out += [{"doc_id": str(rid), "split": split, "label": 0, "text": human},
                {"doc_id": str(rid), "split": split, "label": 1, "text": ai}]
    return out


def build_faid(tok, n_docs=1000, min_tokens=200, seed=C.SEED):
    """Luận văn tiếng Việt do người viết. Đoạn khá ngắn nên chỉ xét tới 200 token."""
    from huggingface_hub import hf_hub_download

    out, seen = [], set()
    for s in ("train", "valid", "test"):
        path = hf_hub_download(C.FAID_REPO, f"FAIDSet-original-format/human-text/{s}.jsonl", repo_type="dataset")
        for i, r in enumerate(read_jsonl(path)):
            text = clean(r["text"])
            if _digest(text) in seen or quality_issue(text) or len(token_ends(text, tok)) < min_tokens:
                continue
            seen.add(_digest(text))
            out.append({"doc_id": f"faid-{s}-{i}", "text": text})
    random.Random(seed).shuffle(out)
    return out[:n_docs]


def fingerprint(docs):
    """Dấu vân tay của docs, để 4 người chắc chắn đang dùng cùng một bộ."""
    return hashlib.sha256(json.dumps(docs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--pilot", type=int, default=0, help="chỉ tạo N bài chạy thử, chia 4 shard")
    p.add_argument("--docs-only", action="store_true", help="chỉ tạo docs.jsonl, đủ cho bước sinh")
    a = p.parse_args()
    tok, seen = load_tokenizer(), set()
    news = news_rows("validation.parquet")
    if a.pilot:
        plan = {"human": {"pilot": a.pilot}, "base": {"pilot": a.pilot}, "extra": {"pilot": 0}}
        docs = build_docs(news, tok, seen, plan)
        write_jsonl(f"{a.out}/pilot_docs.jsonl", docs)
        print(f"pilot: {len(docs)} bài")
        return
    docs = build_docs(news, tok, seen)
    if fingerprint(docs) != C.DOCS_FINGERPRINT:
        raise SystemExit(f"docs.jsonl khác bản của nhóm ({fingerprint(docs)}). Dừng lại, báo nhóm trước khi sinh.")
    write_jsonl(f"{a.out}/docs.jsonl", docs)
    print(f"docs {len(docs)} bài, khớp bản của nhóm ({C.DOCS_FINGERPRINT})")
    if a.docs_only:
        return
    clf = build_classifier(news_rows("train.parquet"), seen)
    write_jsonl(f"{a.out}/classifier.jsonl", clf)
    faid = build_faid(tok)
    write_jsonl(f"{a.out}/faid.jsonl", faid)
    print(f"docs {len(docs)} | classifier {len(clf)} | faid {len(faid)}")


if __name__ == "__main__":
    main()
