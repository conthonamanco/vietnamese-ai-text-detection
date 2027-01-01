"""Gộp điểm các shard, xuất bảng và hình cho báo cáo.

Mặc định chỉ xem thử trên dev. Tập test chỉ mở khi có đủ 4 shard và dùng --final."""
import argparse
import glob
import os
import re
import zipfile

import numpy as np
import pandas as pd

from . import config as C
from .check_scores import check
from .evaluate import FUSIONS, add_fusion, evaluate, false_alarms, median_scores, paired_diff, score_table, watermark_gap

NAMES = {"kgw": "KGW", "ewd": "EWD", "binoculars": "Binoculars", "mdeberta": "mDeBERTa", "viguard": "ViGuard"}
ABLATIONS = {"viguard": "ViGuard", "lr_no_length": "w/o length", "no_wm": "w/o watermark", "no_bino": "w/o Binoculars",
             "no_mdeberta": "w/o mDeBERTa", "first_design": "First design (W only)"}
ATTACK_NAMES = {"clean": "None", "homoglyph": "Homoglyph", "nfd": "NFD", "strip": "No diacritics", "telex": "Telex typos"}
VERSIONS = {"W": "Watermarked AI", "U": "Unwatermarked AI"}
# Màu cố định theo phương pháp, kèm ký hiệu riêng để đọc được khi in đen trắng
STYLE = {"kgw": ("#257de0", "o"), "ewd": ("#f47230", "s"), "binoculars": ("#00b894", "^"),
         "mdeberta": ("#f2a600", "D"), "viguard": ("#ee7fac", "v")}


def load(folder):
    """Đọc scores_s*.zip (tự giải nén) và score_s*/ trong một thư mục."""
    for z in sorted(glob.glob(f"{folder}/scores_s*.zip")):
        with zipfile.ZipFile(z) as f:
            f.extractall(folder, [n for n in f.namelist() if re.fullmatch(r"score_s\d/\w+\.jsonl", n)])
    parts = []
    for d in sorted(glob.glob(f"{folder}/score_s[0-9]")):
        df = score_table(sorted(glob.glob(f"{d}/texts_*.jsonl")), sorted(glob.glob(f"{d}/scores_*.jsonl")))
        parts.append(df.assign(shard=int(d[-1])))
    if not parts:
        raise SystemExit(f"Không thấy scores_s*.zip trong {folder}")
    return pd.concat(parts, ignore_index=True)


def problems(df, final):
    """Các lỗi phải sửa trước khi dùng số liệu."""
    errors = check(df)[1]
    n = int(df.duplicated(["uid", "length"]).sum())
    if n:
        errors.append(f"{n} dòng trùng, có thể một shard bị nộp hai lần")
    if final:
        missing = sorted(set(range(C.N_SHARDS)) - set(df.shard))
        if missing:
            errors.append(f"thiếu shard {missing}, chưa được mở tập test")
        for split, want in C.HUMAN.items():
            got = df[(df.split == split) & (df.version == "H")].doc_id.nunique()
            if got != want:
                errors.append(f"{split}: {got}/{want} bài người viết")
    return errors


def pct(x):
    return "--" if pd.isna(x) else f"{100 * x:.1f}"


def latex(header, rows, groups=None):
    """groups: [(tên nhóm, số cột)] in thành một dòng phía trên tiêu đề."""
    cols = "l" * sum(isinstance(c, str) for c in rows[0][:2]) if rows else "l"
    spec = cols + "r" * (len(header) - len(cols))
    line = lambda cells: " & ".join(str(c).replace("%", r"\%") for c in cells) + r" \\"
    top = []
    if groups:
        start, rules = len(cols) + 1, []
        for _, n in groups:
            rules.append(rf"\cmidrule(lr){{{start}-{start + n - 1}}}")
            start += n
        top = [line([""] * len(cols) + [rf"\multicolumn{{{n}}}{{c}}{{{g}}}" for g, n in groups]), "".join(rules)]
    return "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *top, line(header), r"\midrule",
                      *map(line, rows), r"\bottomrule", r"\end{tabular}", ""])


class Num(float):
    """Số in một chữ số thập phân theo phần trăm; tách khỏi cột chữ."""
    def __str__(self):
        return pct(float(self))


def clean_table(m):
    g = m[(m.attack == "clean") & m.detector.isin(NAMES)].set_index(["version", "detector", "length"])
    rows = [[v, NAMES[d]] + [Num(g[c].get((v, d, n), np.nan)) for c in ("tpr", "auroc") for n in C.LENGTHS]
            for v in VERSIONS for d in NAMES]
    return latex(["Class", "Method"] + [n for _ in "TA" for n in C.LENGTHS], rows,
                 [("TPR@1%FPR", len(C.LENGTHS)), ("AUROC", len(C.LENGTHS))])


def attack_table(m, col, length, version="W"):
    g = m[(m.version == version) & (m.length == length)].set_index(["attack", "normalized", "detector"])[col]
    keys = [("clean", False)] + [(a, n) for a in list(ATTACK_NAMES)[1:] for n in (False, True)]
    rows = [[ATTACK_NAMES[a], "yes" if n else "no"] + [Num(g.get((a, n, d), np.nan)) for d in NAMES] for a, n in keys]
    return latex(["Attack", "Norm."] + list(NAMES.values()), rows)


def ablation_table(m):
    g = m[m.attack == "clean"].set_index(["version", "detector", "length"]).tpr
    return latex(["Variant"] + [n for _ in VERSIONS for n in C.LENGTHS],
                 [[t] + [Num(g.get((v, d, n), np.nan)) for v in VERSIONS for n in C.LENGTHS] for d, t in ABLATIONS.items()],
                 [(t, len(C.LENGTHS)) for t in VERSIONS.values()])


def summary(m):
    """TPR@1%FPR trung bình trên các độ dài, bài sạch, cho từng loại bài AI và cả hai."""
    t = m[m.attack == "clean"].pivot_table(index="detector", columns="version", values="tpr")[list(VERSIONS)]
    return t.assign(mean=t.mean(axis=1)).loc[list(dict.fromkeys([*NAMES, *FUSIONS]))]


def summary_table(m):
    """Bảng chính của báo cáo: trung bình 5 độ dài, phương pháp ở trên, ablation ở dưới."""
    t, names = summary(m), {**NAMES, **{d: n for d, n in ABLATIONS.items() if d != "viguard"}}
    rows = [[n] + [Num(t.loc[d, c]) for c in (*VERSIONS, "mean")] for d, n in names.items()]
    text = latex(["Method", *VERSIONS, "Mean"], rows)
    first = next(line for line in text.splitlines() if line.startswith(ABLATIONS["lr_no_length"]))
    return text.replace(first, "\\midrule\n" + first)


def domain_table(fa):
    g = fa.set_index(["split", "detector", "length"]).fpr
    lengths = [n for n in C.LENGTHS if n in set(fa[fa.split == "faid"].length)]
    return latex(["Domain", "Method", *lengths],
                 [[t, NAMES[d]] + [Num(g.get((s, d, n), np.nan)) for n in lengths]
                  for s, t in (("test", "News"), ("faid", "Theses")) for d in NAMES])


def plot_lengths(m, paths, note=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.edgecolor": "#9c9c9c", "text.color": "#191919",
                         "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    for ax, v in zip(axes, VERSIONS):
        for d in NAMES:
            g = m[(m.attack == "clean") & (m.version == v) & (m.detector == d)].sort_values("length")
            color, marker = STYLE[d]
            y = 100 * g.tpr
            if "tpr_ci" in g:
                lo, hi = (100 * np.array([c[i] for c in g.tpr_ci]) for i in (0, 1))
                ax.fill_between(g.length, lo, hi, color=color, alpha=.12, linewidth=0)
            ax.plot(g.length, y, color=color, marker=marker, markersize=5, linewidth=1.5, label=NAMES[d],
                    markeredgecolor="white", markeredgewidth=.6, clip_on=False, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(C.LENGTHS, [str(n) for n in C.LENGTHS])
        ax.minorticks_off()
        ax.set(title=VERSIONS[v], xlabel="Text length (Qwen tokens)", ylim=(0, 100))
        ax.title.set_size(8.5)
        ax.grid(axis="y", color="#e6e6e6", linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("TPR at 1% FPR (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    if note:
        fig.suptitle(note, fontsize=7, color="#666666", y=.995)
    fig.tight_layout(rect=(0, .09, 1, 1))
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)


def build(df, out, split="test", attack_length=200, tex=None):
    """Tính mọi độ đo, ghi CSV và PNG vào `out`, bảng LaTeX và hình PDF vào `tex` (mặc định là `out`)."""
    tex = tex or out
    for d in (out, tex):
        os.makedirs(d, exist_ok=True)
    df = add_fusion(df)
    dets = list(dict.fromkeys([*NAMES, *FUSIONS]))
    m = pd.concat([evaluate(df, d, v, split=split) for v in VERSIONS for d in dets], ignore_index=True)
    diff = pd.concat([paired_diff(df, "viguard", b, v, split=split)
                      for v in VERSIONS for b in ("ewd", "binoculars", "mdeberta", *FUSIONS) if b != "viguard"], ignore_index=True)
    m.to_csv(f"{out}/metrics.csv", index=False)
    summary(m).to_csv(f"{out}/summary.csv")
    diff.to_csv(f"{out}/viguard_gain.csv", index=False)
    gap = pd.concat([watermark_gap(df, d, split) for d in ("binoculars", "mdeberta")], ignore_index=True)
    gap.to_csv(f"{out}/watermark_gap.csv", index=False)
    median_scores(df, NAMES, split).to_csv(f"{out}/median_scores.csv", index=False)
    tables = {"table_clean": clean_table(m), "table_ablation": ablation_table(m),
              "table_summary": summary_table(m)}
    if split == "test":
        fa = pd.concat([false_alarms(df, d, s) for s in ("test", "faid") for d in dets], ignore_index=True)
        fa.to_csv(f"{out}/false_alarms.csv", index=False)
        tables |= {"table_attack_tpr": attack_table(m, "tpr", attack_length),
                   "table_attack_tpr_unwatermarked": attack_table(m, "tpr", attack_length, "U"),
                   "table_attack_fpr": attack_table(m, "fpr", attack_length), "table_domain": domain_table(fa)}
    for name, text in tables.items():
        with open(f"{tex}/{name}.tex", "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    plot_lengths(m, (f"{out}/fig_length.png", f"{tex}/fig_length.pdf"), "" if split == "test" else "PREVIEW on dev, thresholds fitted on the same split")
    return m, diff


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", default="outputs/scores", help="thư mục chứa scores_s*.zip")
    p.add_argument("--out", default=None, help="mặc định: results nếu --final, outputs/preview nếu không")
    p.add_argument("--final", action="store_true", help="mở tập test, cần đủ 4 shard")
    p.add_argument("--attack-length", type=int, default=200, choices=C.LENGTHS)
    a = p.parse_args()
    df = load(a.scores)
    print(f"shard {sorted(set(df.shard))} | {df.uid.nunique()} văn bản")
    errors = problems(df, a.final)
    if errors:
        raise SystemExit("DỪNG: " + "; ".join(errors))
    out = a.out or ("results" if a.final else "outputs/preview")
    tex = "report/results" if a.final and not a.out else out  # báo cáo LaTeX đọc thẳng từ đây
    m, diff = build(df, out, "test" if a.final else "dev", a.attack_length, tex)
    show = m[m.attack == "clean"]
    for v in VERSIONS:
        print(f"\nTPR@1%FPR (%), {'test' if a.final else 'dev, XEM THỬ'}, {VERSIONS[v]}:")
        g = show[show.version == v].pivot(index="detector", columns="length", values="tpr")
        print((100 * g).round(1).loc[list(dict.fromkeys([*NAMES, *FUSIONS]))].to_string())
    print("\nTrung bình 5 độ dài (%):")
    print((100 * summary(m)).round(1).to_string())
    print(f"\nĐã ghi vào {out}" + (f" và {tex}" if tex != out else ""))


if __name__ == "__main__":
    main()
