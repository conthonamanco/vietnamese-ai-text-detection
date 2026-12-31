"""Kiểm tra điểm đã đủ và đúng chiều trước khi gộp. Chỉ in kết quả của tập dev, không in tập test."""
import argparse
import glob

import numpy as np
from sklearn.metrics import roc_auc_score

from .evaluate import score_table

DETECTORS = ("kgw", "ewd", "binoculars", "mdeberta")


def check(df, detectors=DETECTORS, min_auroc=0.7):
    """Trả về (bảng AUROC trên dev, danh sách lỗi)."""
    errors, table = [], []
    for d in detectors:
        bad = len(df) if d not in df else int((~np.isfinite(df[d].astype(float))).sum())
        if bad:
            errors.append(f"{d}: thiếu {bad}/{len(df)} điểm")
    dev = df[(df.split == "dev") & (df.attack == "clean")]
    for d in [d for d in detectors if d in df]:
        for v in ("U", "W"):
            row = {"detector": d, "so với": v}
            for n, g in dev.dropna(subset=[d]).groupby("length"):
                g = g[g.version.isin(["H", v])]
                if g.version.nunique() == 2:
                    row[n] = round(float(roc_auc_score(g.version == v, g[d])), 3)
            table.append(row)
            longest = max((k for k in row if isinstance(k, int)), default=None)
            expected = v == "W" or d in ("binoculars", "mdeberta")  # watermark không nhận ra U là đúng
            if longest is None:
                errors.append(f"{d}: không có điểm dev cho {v}")
            elif expected and row[longest] < min_auroc:
                errors.append(f"{d}: AUROC {row[longest]} ở {longest} token, có thể ngược chiều")
    return table, errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--texts", required=True)
    p.add_argument("--scores", required=True)
    a = p.parse_args()
    df = score_table(sorted(glob.glob(a.texts)), sorted(glob.glob(a.scores)))
    table, errors = check(df)
    print(f"{df.uid.nunique()} văn bản | {len(df)} mức độ dài")
    print("\nAUROC trên tập dev, theo số token:")
    for r in table:
        print(f"{r['detector']:<11} H-{r['so với']} ", *(f"{n}: {r[n]:.3f} " for n in r if isinstance(n, int)))
    if errors:
        raise SystemExit("\nCHƯA ĐẠT: " + "; ".join(errors))
    print("\nĐẠT: có thể nộp cho nhóm")


if __name__ == "__main__":
    main()
