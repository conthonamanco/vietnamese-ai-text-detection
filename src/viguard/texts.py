"""Ghép bài người + bài AI thành bảng cần chấm, thêm bản bị tấn công."""
import argparse
import glob

from . import config as C
from .attacks import ATTACKS, attack
from .data import length_cuts, load_tokenizer
from .io_utils import read_jsonl, write_jsonl
from .textnorm import clean, normalize, quality_issue


def uid(doc_id, version, atk="clean", norm=False):
    return f"{doc_id}|{version}|{atk}|{int(norm)}"


def clean_rows(docs, gens, tok):
    """Một bài gốc bị loại nếu bất kỳ bản AI nào của nó hỏng, để so sánh theo cặp."""
    by_id = {d["doc_id"]: d for d in docs}
    bad = {g["doc_id"]: quality_issue(g["text"]) for g in gens if quality_issue(g["text"])}
    rows, dropped = [], dict(bad)
    items = [(d["doc_id"], "H", d["human_text"]) for d in docs]
    items += [(g["doc_id"], g["version"], g["text"]) for g in gens if g["doc_id"] in by_id and g["doc_id"] not in bad]
    for doc_id, version, text in items:
        cuts = length_cuts(text, tok)
        if not cuts:
            dropped.setdefault(doc_id, "no_length")
            continue
        text = text[:max(cuts.values())]
        rows.append({"uid": uid(doc_id, version), "doc_id": doc_id, "version": version,
                     "split": by_id[doc_id]["split"], "shard": by_id[doc_id]["shard"],
                     "attack": "clean", "normalized": False, "text": text, "cuts": cuts})
    return rows, dropped


def attack_rows(rows, name, seed=42):
    """Tấn công từng bài; bản chuẩn hoá trùng bản có sẵn thì dùng lại điểm."""
    out = []
    for r in rows:
        key = r["uid"]
        text = attack(name, r["text"], key, seed)
        cuts = {n: len(attack(name, r["text"][:c], key, seed)) for n, c in r["cuts"].items()}
        a = {**r, "uid": uid(r["doc_id"], r["version"], name), "attack": name, "text": text, "cuts": cuts}
        out.append(a)
        b = {**a, "uid": uid(r["doc_id"], r["version"], name, True), "normalized": True,
             "text": normalize(text), "cuts": {n: len(normalize(text[:c])) for n, c in cuts.items()}}
        if b["text"] == r["text"] and b["cuts"] == r["cuts"]:
            b["reuse_of"] = r["uid"]
        elif b["text"] == text and b["cuts"] == cuts:
            b["reuse_of"] = a["uid"]
        out.append(b)
    return out


def faid_rows(rows, tok):
    """Luận văn người viết, chỉ để đo báo nhầm khi đổi miền."""
    out = []
    for i, r in enumerate(rows):
        cuts = length_cuts(r["text"], tok)
        out.append({"uid": uid(r["doc_id"], "H"), "doc_id": r["doc_id"], "version": "H", "split": "faid",
                    "shard": i % C.N_SHARDS, "attack": "clean", "normalized": False,
                    "text": r["text"][:max(cuts.values())], "cuts": cuts})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--docs", required=True)
    p.add_argument("--gen", nargs="+", required=True, help="các file gen_*.jsonl, dùng được dấu *")
    p.add_argument("--out", required=True)
    p.add_argument("--attack-split", default="test")
    p.add_argument("--shard", type=int, default=None, help="chỉ lấy phần của một shard")
    p.add_argument("--faid", default=None, help="faid.jsonl")
    a = p.parse_args()
    gens = [g for pat in a.gen for f in sorted(glob.glob(pat)) for g in read_jsonl(f)]
    if not gens:
        p.error("không thấy bài AI nào trong --gen")
    tok = load_tokenizer()
    mine = lambda rs: [r for r in rs if a.shard is None or r["shard"] == a.shard]
    rows, dropped = clean_rows(mine(read_jsonl(a.docs)), gens, tok)
    if a.faid:
        write_jsonl(f"{a.out}/texts_faid.jsonl", mine(faid_rows(read_jsonl(a.faid), tok)))
    write_jsonl(f"{a.out}/texts_clean.jsonl", rows)
    write_jsonl(f"{a.out}/dropped.jsonl", [{"doc_id": k, "reason": v} for k, v in dropped.items()])
    target = [r for r in rows if r["split"] == a.attack_split]
    for name in ATTACKS:
        write_jsonl(f"{a.out}/texts_{name}.jsonl", attack_rows(target, name))
    print(f"{len(rows)} bài sạch | {len(dropped)} bài gốc có bản hỏng | {len(target)} bài × {len(ATTACKS)} tấn công")


if __name__ == "__main__":
    main()
