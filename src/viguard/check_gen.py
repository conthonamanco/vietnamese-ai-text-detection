"""Kiểm tra phần sinh của một shard trước khi nộp cho nhóm: đủ bài, đúng bài, còn watermark."""
import argparse
import glob
from collections import Counter
from statistics import median

from . import config as C
from .data import length_cuts, load_tokenizer
from .io_utils import read_jsonl
from .textnorm import quality_issue
from .watermark import GreenList, score_text


def check(docs, gens, shard, tok, green, n_z=20):
    """Trả về (báo cáo, danh sách lỗi). Có lỗi thì chưa được nộp."""
    want = {(d["doc_id"], v) for d in docs if d["tier"] == "base" and d["shard"] == shard for v in ("U", "W")}
    have = Counter((g["doc_id"], g["version"]) for g in gens)
    errors = []
    if want - set(have):
        errors.append(f"thiếu {len(want - set(have))}/{len(want)} bài, chạy lại ô sinh văn bản")
    if set(have) - want:
        errors.append(f"{len(set(have) - want)} bài không thuộc shard {shard}")
    if any(n > 1 for n in have.values()):
        errors.append("có bài bị lặp")
    issues = {g["doc_id"]: quality_issue(g["text"]) for g in gens if quality_issue(g["text"])}
    n_docs = max(1, len(want) // 2)
    if len(issues) > 0.1 * n_docs:
        errors.append(f"{len(issues)}/{n_docs} bài gốc có bản hỏng, vượt mốc 10%")
    lengths = [length_cuts(g["text"], tok) for g in gens]
    top = str(max(C.LENGTHS))
    z = {}
    for v in ("U", "W"):
        sample = [(g["text"], c) for g, c in zip(gens, lengths) if g["version"] == v and "100" in c][:n_z]
        scores = [score_text(t, {"100": c["100"]}, tok, green)["100"]["kgw"] for t, c in sample]
        z[v] = median(scores) if scores else None
    if z["U"] is None or z["W"] is None or z["W"] < z["U"] + 1.5:
        errors.append("điểm watermark của W không cao hơn hẳn U")
    report = {"bài": sum(have.values()), "cần": len(want), "bài gốc có bản hỏng": len(issues),
              "lý do": dict(Counter(issues.values())), f"đủ {top} token": sum(top in c for c in lengths),
              "KGW trung vị ở 100 token": z}
    return report, errors


def main():
    from transformers import AutoConfig

    p = argparse.ArgumentParser()
    p.add_argument("--docs", required=True)
    p.add_argument("--gen", nargs="+", required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--show", type=int, default=3, help="số bài mỗi loại in ra để đọc tay")
    a = p.parse_args()
    gens = [g for pat in a.gen for f in sorted(glob.glob(pat)) for g in read_jsonl(f)]
    green = GreenList(AutoConfig.from_pretrained(C.GEN_MODEL).vocab_size)
    report, errors = check(read_jsonl(a.docs), gens, a.shard, load_tokenizer(), green)
    for k, v in report.items():
        print(f"{k}: {v}")
    print("\nĐỌC TAY các bài dưới đây:")
    for v in ("U", "W"):
        for g in [g for g in gens if g["version"] == v][:a.show]:
            print(f"\n[{v}] {g['text'][:600]}")
    if errors:
        raise SystemExit("\nCHƯA ĐẠT: " + "; ".join(errors))
    print("\nĐẠT: có thể nộp cho nhóm")


if __name__ == "__main__":
    main()
