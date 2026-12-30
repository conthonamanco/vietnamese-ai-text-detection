# Bảng công việc nhóm (31/12/2026 - 7/1/2027)

Đi kèm [PLAN.md](PLAN.md). Mọi việc cần GPU chạy trên **Kaggle, chọn GPU T4 x2**. Không dùng GPU máy cá nhân.

## 1. Nguyên tắc chia GPU

- **Mỗi người chỉ dùng tài khoản Kaggle của chính mình.** Việc nặng được chia 4 phần bằng nhau.
- **Hạn mức:** khoảng 30 giờ GPU/tuần/tài khoản, thường làm mới **0:00 UTC thứ Bảy, tức 7:00 sáng 2/1 giờ Việt Nam**. Mỗi người xem lại con số và giờ làm mới trong tài khoản của mình.
- Đồ án rơi vào **hai tuần hạn mức**: tuần A (đến 7:00 ngày 2/1) và tuần B (sau đó). Sinh văn bản dồn vào tuần A, chấm điểm dồn vào tuần B.
- **Trần tự đặt:** tối đa 14 giờ/người ở tuần A và 14 giờ/người ở tuần B. Phần còn lại để chạy lại khi lỗi.

### Trần GPU mỗi người (giờ)

Đây là **mức tối đa cho phép**, không phải thời gian ước tính. Thời gian thật biết sau G0.

| Việc | Tuần | Hoàng | An | Khoa | Nhân |
|---|---|---|---|---|---|
| G0 Chạy thử | A | 2 | 2 | 2 | 2 |
| G1 Sinh văn bản, mỗi người 1/4 | A | 10 | 10 | 10 | 10 |
| **Tổng tuần A** | | **12** | **12** | **12** | **12** |
| G2 Việc riêng (mục 3) | B | 3 | 3 | 3 | 3 |
| G3 Chấm bài sạch, mỗi người 1/4 | B | 3 | 3 | 3 | 3 |
| G4 Chấm một loại tấn công | B | 4 | 4 | 4 | 4 |
| **Tổng tuần B** | | **10** | **10** | **10** | **10** |

### Tránh thời gian chết

1. **Chạy nền, không treo máy.** Thử 5 bài ở chế độ tương tác, rồi dùng *Save & Run All (Commit)*. Phiên tương tác bỏ không sẽ bị ngắt mà vẫn tốn hạn mức.
2. **Bật GPU chỉ khi cần.** Tải và lọc dữ liệu, tấn công ký tự, KGW, logistic regression, vẽ hình: làm trên notebook CPU hoặc máy cá nhân.
3. **Dùng đủ hai GPU.** Khi sinh: chạy 2 tiến trình, mỗi T4 một bản Qwen và nửa số bài. Khi chạy Binoculars: mỗi T4 một mô hình PhoGPT.
4. **Chia lô không quá 6 giờ** để không chạm giới hạn mỗi phiên.
5. **Lưu sau mỗi 50 bài** vào file JSONL, đẩy lên kho Hugging Face private của nhóm. Chạy lại phải tự bỏ qua ID đã có.
6. **Bật GPU là phải có việc:** code đã qua thử 5 bài, dữ liệu đã gắn sẵn.
7. Token Hugging Face để trong Kaggle Secrets, không ghi vào code.

## 2. Quy ước chung (chốt sáng 31/12)

Mọi file là JSONL, UTF-8, nối với nhau bằng `doc_id`:

| File | Cột chính | Người tạo |
|---|---|---|
| `docs.jsonl` | `doc_id, split, shard, tier, prompt, human_text` | Hoàng |
| `gen_s{shard}_{gpu}.jsonl` | `doc_id, version (U/W), text, raw_text, seed` | Mỗi người 1 shard |
| `texts_{clean, homoglyph, nfd, strip, telex}.jsonl` | `uid, doc_id, version (H/U/W), attack, normalized, text, cuts` | Nhân |
| `scores_*.jsonl` | `uid, scores[độ dài][bộ phát hiện]` | Mỗi người |

- **Điểm cao luôn nghĩa là nghiêng về AI.** Binoculars gốc ngược chiều nên phải đổi dấu.
- Độ dài 25/50/100/200/400 tính theo tokenizer Qwen, cắt **văn bản** một lần rồi đưa cho mọi bộ phát hiện.
- Code chấm cả 5 độ dài trong **một lần chạy mô hình**, và bảo đảm bản bị tấn công có cùng nội dung với bản sạch ở mỗi độ dài.
- Watermark của nhóm chạy khớp giữa CPU và GPU. **Không trộn** với văn bản sinh từ MarkLLM.

## 3. Việc chính của từng người

| Người | Vai trò | Việc GPU riêng (G2) | Tấn công phụ trách (G4) | Phần viết |
|---|---|---|---|---|
| **Hoàng** | Dữ liệu | Chấm FAIDSet và 300 bài Gemma | Homoglyph | Problem, Data |
| **An** | Watermark | Đối chiếu KGW/EWD, quét bài người viết | NFC → NFD | Method (watermark), Related Work |
| **Khoa** | Bộ tự động, ViGuard | Fine-tune mDeBERTa | Bỏ dấu | Method (tự động, ViGuard), Results |
| **Nhân** | Đánh giá | Perplexity, BERTScore | Lỗi Telex | Results, Error analysis |

Ai cũng sinh 1/4 dữ liệu (G1), chấm 1/4 bài sạch (G3) và gán nhãn lỗi.

**G1 chia đều:** 600 bài gốc thành 4 shard, mỗi shard khoảng 150 bài × 2 bản (U, W) = **300 bài/người**. Chia đều train/dev/test trong từng shard. File `docs.jsonl` có sẵn 1.000 bài: 600 bài `tier=base` sinh trước, 400 bài `tier=extra` chỉ sinh khi còn thời gian.

## 4. Lịch từng ngày

### Thứ Năm 31/12: chạy thử (G0)

| Người | Sáng | Chiều | Tối (chạy nền) |
|---|---|---|---|
| Hoàng | Tải VietBinoculars, giao 50 bài **trước 11:00** | Lọc trùng, chia tập, tạo `docs.jsonl` | Thử Qwen 7B 4-bit trên 20 bài để so chất lượng |
| An | Chạy `00_pilot.ipynb` với `QUICK=True` | Chạy đủ 50 bài × 2 bản, đo token/giây | Chạy G1 shard của mình nếu đã đạt |
| Khoa | Xin quyền PhoGPT, chạy thử trên 5 đoạn tự gõ | Chấm 50 bài, kiểm tra chiều điểm | Thử fine-tune mDeBERTa trên 100 bài |
| Nhân | Đọc và kiểm tra `attacks.py`, `textnorm.py` (CPU) | Kiểm tra `evaluate.py`, đọc tay bài sinh ra | Thử lưu và chạy tiếp trên Kaggle |

**Họp 20:00, chốt:**
- [ ] 50 bài đi hết quy trình, z của bài có watermark cao hơn hẳn bài không có
- [ ] Bài lỗi dưới khoảng 10%, nếu không thì đổi sang 7B 4-bit
- [ ] PhoGPT chạy được, nếu không thì đổi sang cặp Qwen2.5-1.5B
- [ ] Quy mô theo tốc độ đo được (bảng dưới)
- [ ] Hạn mức Kaggle bị trừ bao nhiêu cho mỗi giờ dùng T4 x2

| Tổng tốc độ cả 2 GPU | Thời gian sinh/người (600 bài gốc) | Quyết định |
|---|---|---|
| Dưới 4 token/giây | Trên 9 giờ | Giảm còn 400 bài gốc |
| 4-15 token/giây | 2,4-9 giờ | Giữ 600 bài gốc |
| Trên 15 token/giây | Dưới 2,4 giờ | Sinh thêm phần còn lại, thành 1.000 bài gốc |

Cách tính: 300 bài × 430 token = 129.000 token/người. Cộng tốc độ in ra của hai GPU.

### Thứ Sáu 1/1: sinh văn bản (G1)

| Người | GPU chạy nền | Việc trong lúc chờ (không GPU) |
|---|---|---|
| Hoàng | G1 shard 0 | Chuẩn bị 4.000 bài cho mDeBERTa, lọc FAIDSet |
| An | G1 shard 1 | Viết phần đo báo nhầm KGW/EWD trên bài người viết; hỗ trợ ai bị lỗi khi sinh |
| Khoa | G1 shard 2 | Đọc kỹ `binoculars.py`, `classifier.py`, chuẩn bị notebook fine-tune |
| Nhân | G1 shard 3 | Kiểm tra tấn công trên 50 bài, dựng code vẽ hình |

**Mốc 22:00:** mỗi shard xong ít nhất 70%. Ai chậm thì chuyển bớt `doc_id` cho người đã xong.

### Thứ Bảy 2/1: xong dữ liệu, bắt đầu chấm (G2)

| Người | Trước 7:00 | Ban ngày | Tối (chạy nền) |
|---|---|---|---|
| Hoàng | Shard 0 xong | Gộp 4 shard, lọc bài hỏng, **khoá dữ liệu lúc 12:00** | Chấm FAIDSet, Gemma |
| An | Shard 1 xong | Kiểm tra 20 bài/bản, viết Related Work | Quét KGW/EWD trên bài người viết |
| Khoa | Shard 2 xong | Kiểm tra trùng bài | **Fine-tune mDeBERTa**, xong trước sáng 3/1 |
| Nhân | Shard 3 xong | Tạo 4 file tấn công cho tập test | Perplexity, BERTScore |

### Chủ Nhật 3/1: kết quả chính (G3)

| Người | GPU | Không GPU |
|---|---|---|
| Hoàng | Chấm 1/4 bài sạch bằng mọi bộ | Viết Problem, Data |
| An | Chấm 1/4 bài sạch bằng mọi bộ | Viết Method (watermark) |
| Khoa | Chấm 1/4 bài sạch bằng mọi bộ | Huấn luyện ViGuard trên train, chọn ngưỡng trên dev |
| Nhân | Chấm 1/4 bài sạch bằng mọi bộ | Gộp điểm, vẽ Hình 2 và Bảng 1 |

Khoa giao trọng số mDeBERTa **trước 9:00**. Trong lúc chờ, ba người còn lại chấm Binoculars và watermark trước.

**Mốc 22:00:** có Hình 2 (kết quả theo độ dài) và Bảng 1.

### Thứ Hai 4/1: tấn công và ablation (G4)

| Người | GPU | Không GPU |
|---|---|---|
| Hoàng | Chấm homoglyph bằng mọi bộ | Chạy E4: báo nhầm trên FAIDSet |
| An | Chấm NFD bằng mọi bộ | Hoàn thiện Method |
| Khoa | Chấm bỏ dấu bằng mọi bộ | Ablation ViGuard |
| Nhân | Chấm Telex bằng mọi bộ | Bootstrap, Bảng 2 và 3 |

- Nếu chuẩn hoá trả lại đúng văn bản sạch hoặc không đổi gì, **dùng lại điểm đã có**, không chấm lại.
- Diễn đạt lại 100 bài chỉ làm nếu An còn dư GPU và xong việc trước 18:00.

**Mốc 22:00: ngừng thêm thí nghiệm.** Phần nào chưa xong thì đưa vào hạn chế.

### Thứ Ba 5/1: phân tích và viết

- **Sáng, cả nhóm:** mỗi người đọc 25 lượt lỗi, để 50 lỗi được hai người gán nhãn độc lập.
- **Chiều:** ghép phần viết vào template ACL. Khoa và Nhân viết Results; Hoàng viết Introduction; An viết Conclusion.
- **Mốc 22:00:** bản nháp đủ các mục.

### Thứ Tư 6/1: hoàn thiện

| Người | Việc |
|---|---|
| Hoàng | Kiểm tra trích dẫn, nguồn hình, giấy phép dữ liệu |
| An | Đóng gói code, dữ liệu; đưa lên Google Drive |
| Khoa | Rút gọn còn 4 trang, sửa tiếng Anh |
| Nhân | Đối chiếu từng con số trong bài với file kết quả |

### Thứ Năm 7/1: nộp

- [ ] Đọc lại toàn bài, đúng template, không quá 4 trang chính
- [ ] Mở link Drive bằng cửa sổ ẩn danh
- [ ] **Nộp trước 18:00**, không đợi đến cuối ngày

## 5. Khi có sự cố

| Sự cố | Xử lý |
|---|---|
| Một người gần chạm trần tuần | Chuyển phần còn lại cho thành viên còn nhiều giờ nhất chạy trên tài khoản của họ |
| Phiên bị ngắt giữa chừng | Chạy lại; code bỏ qua ID đã lưu |
| Hết bộ nhớ GPU | Giảm batch; nếu vẫn lỗi thì cắt lô nhỏ hơn hoặc dùng 4-bit |
| mDeBERTa trễ | Dùng kết quả Binoculars trước, bổ sung mDeBERTa sau |
| ViGuard chưa chạy được tối 4/1 | Bỏ RQ3, đổi tên đề tài theo hướng so sánh |

## 6. Cập nhật hằng ngày

Mỗi người nhắn vào nhóm lúc 21:30: **đã xong gì, đang kẹt gì, còn bao nhiêu giờ GPU**.

| Giờ GPU còn lại | 31/12 | 1/1 | 2/1 | 3/1 | 4/1 |
|---|---|---|---|---|---|
| Hoàng | | | | | |
| An | | | | | |
| Khoa | | | | | |
| Nhân | | | | | |
