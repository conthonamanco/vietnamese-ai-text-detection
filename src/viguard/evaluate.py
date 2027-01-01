"""Gộp điểm, chọn ngưỡng trên dev, tính độ đo, ViGuard."""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .io_utils import read_jsonl

META = ["uid", "doc_id", "version", "split", "attack", "normalized"]


def score_table(text_files, score_files):
    """Một dòng cho mỗi (văn bản, độ dài), mỗi bộ phát hiện một cột."""
    scores = {}
    for f in score_files:
        for r in read_jsonl(f):
            for n, d in r["scores"].items():
                scores.setdefault(r["uid"], {}).setdefault(n, {}).update(d)
    rows = []
    for f in text_files:
        for t in read_jsonl(f):
            for n in t["cuts"]:
                s = scores.get(t.get("reuse_of") or t["uid"], {}).get(n, {})
                rows.append({**{k: t[k] for k in META}, "length": int(n), **s})
    return pd.DataFrame(rows)


def threshold_at_fpr(human, fpr=C.TARGET_FPR):
    """Ngưỡng nhỏ nhất để không quá fpr bài người bị báo nhầm (AI nếu điểm > ngưỡng)."""
    return float(np.quantile(np.asarray(human, float), 1 - fpr, method="higher"))


def summarize(human, ai, thr):
    human, ai = np.asarray(human, float), np.asarray(ai, float)
    y = np.r_[np.zeros(len(human)), np.ones(len(ai))]
    return {"auroc": roc_auc_score(y, np.r_[human, ai]), "tpr": float((ai > thr).mean()),
            "fpr": float((human > thr).mean()), "n_human": len(human), "n_ai": len(ai)}


@lru_cache(maxsize=16)
def _weights(size, n, seed):
    """Số lần mỗi bài được chọn trong n lần lấy mẫu lại."""
    return np.random.default_rng(seed).multinomial(size, np.full(size, 1 / size), size=n).astype(float)


def _resample(flags, n, seed):
    """n lần lấy mẫu lại theo dòng (bài gốc), trả về tỷ lệ mỗi cột; NaN là bài không có bản đó."""
    ok = ~np.isnan(flags)
    val = np.where(ok, flags, 0.0)
    w = _weights(len(flags), n, seed)
    with np.errstate(invalid="ignore"):
        return (w @ val) / (w @ ok)


def _flags(s, thr):
    """1 nếu vượt ngưỡng, 0 nếu không, NaN nếu thiếu điểm."""
    return np.where(s.isna(), np.nan, (s > thr).astype(float))


def _ci(samples):
    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_ci(df, col, thr, version, n=1000, seed=C.SEED):
    """Khoảng tin cậy 95%, lấy mẫu lại theo bài gốc. df: bản H và `version` ở một độ dài."""
    wide = df.pivot_table(index="doc_id", columns="version", values=col)
    r = _resample(np.column_stack([_flags(wide[version], thr), _flags(wide["H"], thr)]), n, seed)
    return {"tpr_ci": _ci(r[:, 0]), "fpr_ci": _ci(r[:, 1])}


def _dev_human(df, col, length):
    ok = (df.split == "dev") & (df.version == "H") & (df.attack == "clean") & (df.length == length)
    return df[ok][col].dropna()


def evaluate(df, col, version="W", ci=True, split="test"):
    """Ngưỡng lấy từ bài người dev, bản sạch, đúng độ dài đó; áp nguyên lên `split`.

    split="dev" chỉ để xem thử: ngưỡng và số đo cùng một tập nên hơi lạc quan."""
    out = []
    for (atk, norm, n), g in df[df.split == split].groupby(["attack", "normalized", "length"]):
        g = g.dropna(subset=[col])
        ref = _dev_human(df, col, n)
        h, a = g[g.version == "H"][col], g[g.version == version][col]
        if not (len(ref) and len(h) and len(a)):
            continue
        thr = threshold_at_fpr(ref)
        row = {"detector": col, "version": version, "attack": atk, "normalized": norm, "length": n, **summarize(h, a, thr)}
        out.append({**row, **(bootstrap_ci(g[g.version.isin(["H", version])], col, thr, version) if ci else {})})
    return pd.DataFrame(out)


def false_alarms(df, col, split):
    """Tỷ lệ báo nhầm trên bài người viết của `split`, giữ nguyên ngưỡng chọn trên tin tức."""
    out = []
    h = df[(df.split == split) & (df.version == "H") & (df.attack == "clean")]
    for n, g in h.dropna(subset=[col]).groupby("length"):
        f = _flags(g[col], threshold_at_fpr(_dev_human(df, col, n)))
        out.append({"detector": col, "split": split, "length": n, "fpr": f.mean(),
                    "fpr_ci": _ci(_resample(f[:, None], 1000, C.SEED)), "n": len(f)})
    return pd.DataFrame(out)


def paired_diff(df, a, b, version="W", split="test"):
    """Chênh lệch TPR@1%FPR (a trừ b) trên cùng các bài, kèm khoảng tin cậy 95%."""
    out = []
    g = df[(df.split == split) & (df.version == version) & (df.attack == "clean")].dropna(subset=[a, b])
    for n, x in g.groupby("length"):
        f = [_flags(x[c], threshold_at_fpr(_dev_human(df, c, n))) for c in (a, b)]
        d = (f[0] - f[1])[:, None]
        out.append({"a": a, "b": b, "version": version, "length": n, "diff": d.mean(), "diff_ci": _ci(_resample(d, 1000, C.SEED))})
    return pd.DataFrame(out)


def watermark_gap(df, col, split="test"):
    """Watermark làm bộ phát hiện `col` yếu đi bao nhiêu: TPR trên U trừ TPR trên W, cùng bài gốc, kèm khoảng tin cậy 95%."""
    out = []
    g = df[(df.split == split) & (df.attack == "clean") & df.version.isin(["U", "W"])]
    for n, x in g.groupby("length"):
        wide = x.pivot(index="doc_id", columns="version", values=col).dropna()
        thr = threshold_at_fpr(_dev_human(df, col, n))
        d = (_flags(wide.U, thr) - _flags(wide.W, thr))[:, None]
        out.append({"detector": col, "length": n, "diff": d.mean(), "diff_ci": _ci(_resample(d, 1000, C.SEED)), "n": len(d)})
    return pd.DataFrame(out)


def median_scores(df, cols, split="test"):
    """Điểm trung vị của mỗi bộ theo kiểu tấn công và loại văn bản, để giải thích vì sao TPR thay đổi."""
    keys = ["attack", "normalized", "version", "length"]
    return df[df.split == split].groupby(keys)[list(cols)].median().reset_index()


# Tên -> (đặc trưng, loại bài AI dùng để học). Chốt trên dev ngày 31/12, trước khi mở tập test.
# lr_no_length là baseline theo arXiv 2508.13131; first_design là thiết kế ban đầu, chỉ học bài có watermark.
FUSIONS = {
    "viguard": (("wm", "bino", "mdeberta", "len"), "UW"),
    "lr_no_length": (("wm", "bino", "mdeberta"), "UW"),
    "no_wm": (("bino", "mdeberta", "len"), "UW"),
    "no_bino": (("wm", "mdeberta", "len"), "UW"),
    "no_mdeberta": (("wm", "bino", "len"), "UW"),
    "first_design": (("wm", "bino", "len"), "W"),
}


def features(df, parts, wm="ewd"):
    x = {p: df[{"wm": wm, "bino": "binoculars"}.get(p, p)] for p in parts if p != "len"}
    if "len" in parts:
        ln = np.log(df["length"].astype(float))
        x |= {f"{p}_len": x[p] * ln for p in list(x)} | {"len": ln}
    return pd.DataFrame(x)


def add_fusion(df, wm="ewd"):
    """Thêm một cột điểm cho mỗi bản trong FUSIONS. Học trên train, chỉ bản sạch, Human so với AI."""
    df = df.copy()
    ok = df[[wm, "binoculars", "mdeberta"]].notna().all(axis=1)
    tr = df[ok & (df.split == "train") & (df.attack == "clean")]
    for name, (parts, ai) in FUSIONS.items():
        t = tr[tr.version.isin(["H", *ai])]
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        clf.fit(features(t, parts, wm), (t.version != "H").astype(int))
        df.loc[ok, name] = clf.decision_function(features(df[ok], parts, wm))
    return df
