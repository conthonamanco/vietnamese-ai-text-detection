"""Gộp điểm, chọn ngưỡng trên dev, tính độ đo, ViGuard."""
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


def bootstrap_ci(df, col, thr, version, n=1000, seed=C.SEED):
    """Khoảng tin cậy 95%, lấy mẫu lại theo bài gốc. df: bản H và `version` ở một độ dài."""
    rng = np.random.default_rng(seed)
    wide = df.pivot_table(index="doc_id", columns="version", values=col)
    h, a = wide["H"].to_numpy(), wide[version].to_numpy()
    res = []
    for _ in range(n):
        i = rng.integers(0, len(wide), len(wide))
        hh, aa = h[i], a[i]
        hh, aa = hh[~np.isnan(hh)], aa[~np.isnan(aa)]
        if len(hh) and len(aa):
            res.append(((aa > thr).mean(), (hh > thr).mean()))
    lo, hi = np.percentile(np.array(res), [2.5, 97.5], axis=0)
    return {"tpr_ci": (lo[0], hi[0]), "fpr_ci": (lo[1], hi[1])}


def evaluate(df, col, version="W", ci=True):
    """Ngưỡng lấy từ bài người dev, bản sạch, đúng độ dài đó; áp nguyên lên test."""
    out = []
    dev = df[(df.split == "dev") & (df.version == "H") & (df.attack == "clean")]
    test = df[df.split == "test"]
    for (atk, norm, n), g in test.groupby(["attack", "normalized", "length"]):
        g = g.dropna(subset=[col])
        ref = dev[dev.length == n][col].dropna()
        h, a = g[g.version == "H"][col], g[g.version == version][col]
        if not (len(ref) and len(h) and len(a)):
            continue
        thr = threshold_at_fpr(ref)
        row = {"detector": col, "version": version, "attack": atk, "normalized": norm, "length": n, **summarize(h, a, thr)}
        out.append({**row, **(bootstrap_ci(g[g.version.isin(["H", version])], col, thr, version) if ci else {})})
    return pd.DataFrame(out)


def features(df, wm="ewd", use_length=True):
    x = {"wm": df[wm], "bino": df["binoculars"]}
    if use_length:
        ln = np.log(df["length"].astype(float))
        x |= {"len": ln, "wm_len": df[wm] * ln, "bino_len": df["binoculars"] * ln}
    return pd.DataFrame(x)


def add_fusion(df, wm="ewd"):
    """Thêm hai cột: viguard (có độ dài) và lr_no_length (baseline theo arXiv 2508.13131).

    Học trên train, chỉ bản sạch, Human so với W."""
    df = df.copy()
    ok = df[[wm, "binoculars"]].notna().all(axis=1)
    tr = df[ok & (df.split == "train") & (df.attack == "clean") & df.version.isin(["H", "W"])]
    for name, use_len in (("viguard", True), ("lr_no_length", False)):
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        clf.fit(features(tr, wm, use_len), (tr.version == "W").astype(int))
        df.loc[ok, name] = clf.decision_function(features(df[ok], wm, use_len))
    return df
