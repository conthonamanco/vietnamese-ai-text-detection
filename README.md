# ViGuard

So sánh watermark và phát hiện tự động cho văn bản AI tiếng Việt, theo độ dài và tấn công Unicode, kèm một bộ kết hợp hai hướng. Đồ án môn Nhập môn Xử lý ngôn ngữ tự nhiên.

- Kế hoạch: [PLAN.md](PLAN.md)
- Việc từng người theo ngày: [TASKS.md](TASKS.md)

## Bắt đầu (Kaggle)

1. Đăng nhập Hugging Face, vào [PhoGPT-4B](https://huggingface.co/vinai/PhoGPT-4B) và [PhoGPT-4B-Chat](https://huggingface.co/vinai/PhoGPT-4B-Chat), đồng ý điều khoản. Mỗi thành viên phải tự làm.
2. Tạo token Hugging Face, lưu vào Kaggle Secrets với tên `HF_TOKEN`. **Không ghi token vào code.**
3. Import `notebooks/00_pilot.ipynb` vào Kaggle, chọn **GPU T4 x2**, bật Internet. Repo private thì thêm `GH_TOKEN` (chỉ quyền đọc) vào Kaggle Secrets.
4. Chạy với `QUICK = True`. Ổn thì đổi thành `False` rồi bấm **Save & Run All**.

## Các lệnh

Đặt `PYTHONPATH=src` trước khi chạy.

```bash
# Dữ liệu: docs.jsonl, classifier.jsonl, faid.jsonl (một người chạy, chia sẻ cho cả nhóm)
python -m viguard.data --out outputs

# Sinh văn bản: mỗi người một --shard (0-3), mỗi GPU một --part
python -m viguard.generate --docs outputs/docs.jsonl --shard 0 --part 0 --parts 2 --out outputs/gen_s0_0.jsonl
python -m viguard.generate --docs outputs/docs.jsonl --shard 0 --part 1 --parts 2 --out outputs/gen_s0_1.jsonl

# Ghép bài, tạo 4 bản tấn công
python -m viguard.texts --docs outputs/docs.jsonl --gen "outputs/gen_s*.jsonl" --out outputs

# Fine-tune mDeBERTa
python -m viguard.classifier --data outputs/classifier.jsonl --out outputs/mdeberta

# Chấm điểm: watermark | binoculars | mdeberta
python -m viguard.score --texts outputs/texts_clean.jsonl --shard 0 --detector binoculars --out outputs/scores_clean_binoculars_s0.jsonl
python -m viguard.score --texts outputs/texts_nfd.jsonl --detector mdeberta --checkpoint outputs/mdeberta --out outputs/scores_nfd_mdeberta.jsonl
```

Lệnh sinh và chấm chạy lại sẽ tự bỏ qua bài đã xong. Các hàm tính ngưỡng, độ đo, khoảng tin cậy và ViGuard nằm trong `src/viguard/evaluate.py`.

## Quy ước

- `H`: người viết. `U`: AI không watermark. `W`: AI có watermark.
- Mọi điểm: **càng cao càng nghiêng về AI**. Binoculars đã được đổi dấu.
- KGW và EWD chấm trên **cùng** bản `W`, vì hai cách này sinh văn bản như nhau và chỉ khác ở bước phát hiện.
- Watermark được viết lại, không trộn với văn bản sinh từ MarkLLM.

## Kiểm thử

```bash
pip install -r requirements.txt
pytest tests
```

## Nguồn

Watermark: Kirchenbauer et al. (2023), Lu et al. (2024), tham khảo mã [MarkLLM](https://github.com/THU-BPM/MarkLLM) (Apache-2.0). Binoculars: [Hans et al. (2024)](https://github.com/ahans30/Binoculars), cặp PhoGPT theo [VietBinoculars](https://arxiv.org/abs/2509.26189). Dữ liệu: [tin tức VietBinoculars](https://huggingface.co/datasets/trieunh/vietnamese.human.ai.news.sets) (Apache-2.0), [FAIDSet](https://huggingface.co/datasets/ngocminhta/FAIDSet) (MIT).
