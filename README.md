# ViGuard

Phát hiện văn bản tiếng Việt do AI viết: so sánh **watermark** với **phát hiện tự động**, và kết hợp hai hướng. Đồ án môn Nhập môn Xử lý ngôn ngữ tự nhiên, phát triển từ bài *Watermark vs. Automatic Detection* (Uchendu, ACL Industry 2026).

**Bài toán.** Đầu vào là một đoạn văn tiếng Việt, đầu ra là *người viết* hoặc *AI viết*. Nhóm khảo sát:

1. Hướng nào đáng tin hơn khi văn bản ngắn, từ 25 đến 400 token?
2. Mỗi hướng chịu được đến đâu khi văn bản bị bỏ dấu, gõ lỗi Telex, đổi dạng Unicode hoặc thay ký tự nhìn giống?
3. Kết hợp hai hướng có tốt hơn dùng riêng từng hướng không?

## Phương pháp

| Thành phần | Lựa chọn |
|---|---|
| Sinh văn bản | Qwen2.5-3B-Instruct |
| Watermark | KGW, EWD |
| Phát hiện tự động | Binoculars (cặp PhoGPT-4B), mDeBERTa-v3-base fine-tune |
| Kết hợp (ViGuard) | Chuẩn hoá Unicode + logistic regression trên điểm EWD, Binoculars, mDeBERTa và độ dài; học từ cả bài AI có và không watermark |
| Độ đo | TPR tại FPR 1%, AUROC, khoảng tin cậy bootstrap |

## Dữ liệu

| Nguồn | Vai trò | Số lượng |
|---|---|---|
| [Tin tức VietBinoculars](https://huggingface.co/datasets/trieunh/vietnamese.human.ai.news.sets) | Bài người viết | 2.300 |
| Nhóm tự sinh | Bài AI, có và không watermark | 2.000 |
| Tin tức VietBinoculars, người viết và Sailor2 | Fine-tune mDeBERTa | 4.000 |
| [FAIDSet](https://huggingface.co/datasets/ngocminhta/FAIDSet) | Đo báo nhầm trên văn bản học thuật | tối đa 1.000 đoạn |

Bài gốc được chia tập trước khi sinh văn bản. Mỗi bài gốc sinh ra một bản có và một bản không có watermark.

| | Train | Dev | Test |
|---|---|---|---|
| Bài người viết | 300 | 1.000 | 1.000 |
| Bài AI | 600 | 400 | 1.000 |

## Cấu trúc

```
src/viguard/   dữ liệu, sinh văn bản, watermark, bộ phát hiện, tấn công, đánh giá
notebooks/     notebook chạy trên Kaggle
scripts/       mã tạo ra các notebook
tests/         kiểm thử
report/        báo cáo LaTeX theo mẫu ACL
```

## Chạy

**Trên Kaggle** (GPU T4 x2, Persistence *Files only*, bật Internet): import notebook, sửa số shard nếu có rồi bấm *Run All*.

| Notebook | Việc | Thời gian |
|---|---|---|
| `00_pilot.ipynb` | Chạy thử toàn bộ quy trình trên 4 hoặc 50 bài | khoảng 10 phút với 50 bài |
| `01_generate.ipynb` | Sinh văn bản AI, chia 4 shard, mỗi shard 500 bài | khoảng 20 phút/shard |
| `02_mdeberta.ipynb` | Fine-tune mDeBERTa | khoảng 25 phút |
| `03_score.ipynb` | Chấm một shard bằng mọi bộ phát hiện, gồm bài sạch, 4 kiểu tấn công và FAIDSet | khoảng 35 phút/shard |

- `00_pilot` và `03_score` cần `HF_TOKEN` trong Kaggle Secrets và quyền truy cập [PhoGPT-4B](https://huggingface.co/vinai/PhoGPT-4B), [PhoGPT-4B-Chat](https://huggingface.co/vinai/PhoGPT-4B-Chat).
- `03_score` cần file kết quả của `01_generate` và `02_mdeberta` trong mục Input. Nếu tự fine-tune lại mDeBERTa, cập nhật `CLASSIFIER_SHA` trong `src/viguard/config.py`.

**Gộp điểm và xuất bảng, biểu đồ** (trên máy, không cần GPU): đặt các file `scores_s*.zip` vào `outputs/scores/` rồi chạy với `PYTHONPATH=src`:

```bash
python -m viguard.report           # xem thử trên dev
python -m viguard.report --final   # kết quả trên test, cần đủ 4 shard
```

Với `--final`, số liệu CSV nằm trong `results/`, còn bảng và hình cho báo cáo nằm trong `report/results/`.

**Kiểm thử trên máy:**

```bash
pip install -r requirements.txt
pytest tests
```

Từng bước có thể chạy riêng bằng `python -m viguard.<module> --help` với `PYTHONPATH=src`. Các module: `data`, `generate`, `check_gen`, `texts`, `classifier`, `score`, `check_scores`, `report`.

## Tham khảo

KGW (Kirchenbauer et al., 2023) và EWD (Lu et al., 2024), viết lại theo [MarkLLM](https://github.com/THU-BPM/MarkLLM). [Binoculars](https://github.com/ahans30/Binoculars) (Hans et al., 2024), cặp mô hình theo [VietBinoculars](https://arxiv.org/abs/2509.26189).
