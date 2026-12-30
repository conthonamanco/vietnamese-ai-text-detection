# Kế hoạch đồ án: Watermark và phát hiện tự động cho văn bản AI tiếng Việt

- **Tên gợi ý:** *Watermark vs. Automatic Detection for Vietnamese LLM Text: Length, Unicode Attacks, and Fusion*
- **Thành viên:** Hoàng, An, Khoa, Nhân
- **Paper được giao:** Uchendu (2026), *Synthetic Text Detection in the Age of Large Language Models: Watermark vs. Automatic Detection*, ACL 2026 Industry Track
- **Hạn nộp:** hết ngày **7/1/2027**
- **Trạng thái (30/12/2026):** đã xong seminar; chưa có code và chưa chạy thực nghiệm. Quy mô đã thu gọn cho vừa 8 ngày, chốt sau khi chạy thử 50 bài.
- **Điểm cộng:** lấy từ dữ liệu tiếng Việt

## 1. Tóm tắt

**Câu hỏi trung tâm:** với văn bản tiếng Việt, khi nào nên tin watermark, khi nào nên tin bộ phát hiện tự động, và kết hợp hai bên có tốt hơn khi văn bản ngắn không?

| Hạng mục | Lựa chọn |
|---|---|
| Mô hình sinh | Qwen2.5-3B-Instruct |
| Watermark | KGW, EWD (viết lại theo mã MarkLLM) |
| Phát hiện tự động | Binoculars với cặp PhoGPT-4B; mDeBERTa-v3-base fine-tune |
| Kết hợp (phần của nhóm) | ViGuard: chuẩn hoá Unicode + logistic regression có xét độ dài |
| Dữ liệu tải về | VietBinoculars, FAIDSet |
| Dữ liệu tự sinh | 1.200 bài AI (tăng lên 2.000 nếu máy chạy kịp) |
| Chi phí | 0 đồng: mô hình mở, chạy trên Kaggle |

## 2. Yêu cầu của đề

- Trọng tâm là **thực nghiệm và phân tích**, không bắt buộc tái hiện paper. Được đổi dữ liệu, mô hình nếu giải thích được.
- Nên có ít nhất một baseline. Báo cáo phải có cả phân tích định lượng và định tính.
- **Báo cáo:** tiếng Anh, ACL Short Paper, tối đa 4 trang chính (không tính References), nộp PDF, kèm link Google Drive chứa code và dữ liệu.
- **Seminar:** đã hoàn thành.
- **Điểm cộng:** nhóm lấy bằng cách làm toàn bộ thực nghiệm trên **dữ liệu tiếng Việt**, gồm cả bộ 1.200 bài nhóm tự sinh.

## 3. Paper gốc và khoảng trống

**Paper đã làm:** 6 cỡ Qwen2.5, 6 watermark (KGW, UPV, SWEET, EWD, TS, Unbiased), 2 bộ tự động (Binoculars, MAGE), 3 tấn công (homoglyph, sai chính tả, diễn đạt lại), 2 bộ dữ liệu tiếng Anh (ngắn và dài).

**Kết luận của paper:** không bộ nào thắng mọi trường hợp. Bộ tự động tốt hơn với văn bản ngắn; watermark chịu lỗi chính tả tốt hơn.

| Điểm yếu | Bằng chứng | Nhóm khắc phục |
|---|---|---|
| Không có văn bản người viết | Lớp "unwatermarked" cũng do LLM sinh | Thêm lớp Human, đo tỷ lệ báo nhầm |
| Chỉ dùng accuracy từng lớp | TS nhận sai toàn bộ văn bản không watermark (Bảng 4) nhưng vẫn trông "bền" | Dùng AUROC và TPR@1%FPR |
| Chưa giải thích kỹ lỗi ở văn bản ngắn | Tác giả chỉ nêu phỏng đoán | Khảo sát theo số token, đối chiếu lý thuyết |
| Số liệu không khớp | Bài viết ghi Binoculars đạt 86-98% với văn bản dài; Hình 5c chỉ khoảng 50-80% ở 1.5B, 7B, 14B, 32B | Tự đo lại |
| Chỉ có tiếng Anh | Tác giả tự nêu là hạn chế | Làm trên tiếng Việt |

**Vì sao watermark yếu ở văn bản ngắn.** KGW đếm số token "xanh" `g` trong `T` token:

```
z = (g - γT) / sqrt(T·γ·(1-γ))
```

Với γ = 0,5, điểm z tối đa là √T. Muốn vượt ngưỡng mặc định z = 4 thì cần:

| Số token | 16 | 22 | 50 | 100 | 200 | 400 | 600 |
|---|---|---|---|---|---|---|---|
| Tỷ lệ token xanh tối thiểu | 100% | 93% | 78% | 70% | 64% | 60% | 58% |

## 4. Mô tả bài toán

- **Đầu vào:** một đoạn văn tiếng Việt dài 25-400 token; phía watermark có thêm khoá bí mật.
- **Đầu ra:** một điểm số và nhãn **Human** hoặc **AI**.
- **Ví dụ:** đoạn tin 60 token do Qwen sinh có watermark → `AI`. Đoạn tin 60 token của phóng viên → `Human`.

| Ký hiệu | Loại văn bản | Watermark phải nói | Bộ tự động phải nói |
|---|---|---|---|
| H | Người viết | Không có | Human |
| U | AI, không watermark | Không có | AI |
| W | AI, có watermark | Có | AI |

**Lưu ý khi so sánh:** hai bên không giải cùng một bài toán. So trực tiếp trên cặp **H-W**; báo riêng **H-U** để thấy watermark không phát hiện được AI không gắn watermark.

**Ngoài phạm vi:** văn bản người và AI viết chung, đánh cắp hoặc giả mạo khoá, huấn luyện LLM mới, nhận diện cụ thể mô hình nào đã sinh.

## 5. Câu hỏi nghiên cứu và đóng góp

- **RQ1 (độ dài):** cần bao nhiêu token để watermark vượt bộ tự động?
- **RQ2 (tấn công):** tấn công nào phá được bên nào, chuẩn hoá Unicode cứu được bao nhiêu?
- **RQ3 (kết hợp):** ViGuard có hơn từng bộ riêng lẻ ở văn bản ngắn không?
- **RQ4 (đổi miền):** ngưỡng chọn trên tin tức có còn đúng với luận văn không?

**Đóng góp dự kiến:**
1. So sánh hai hướng trên tiếng Việt, có văn bản người viết và kiểm soát độ dài.
2. Tấn công đặc thù tiếng Việt: bỏ dấu, NFC → NFD, lỗi gõ Telex.
3. Bộ kết hợp có xét độ dài, kèm chuẩn hoá Unicode.

**Không được nhận là mới:** ghép watermark với bộ phát hiện tự động đã có ở arXiv 2508.13131; Binoculars tiếng Việt đã có ở arXiv 2509.26189. Phải trích dẫn và dùng làm baseline. Cần rà thêm tài liệu trước khi viết chữ "first".

## 6. Dữ liệu

### 6.1. Nguồn

| Dữ liệu | Vai trò | Số lượng |
|---|---|---|
| Tin tức người viết, bộ VietBinoculars | Lớp Human chính | 2.300 bài |
| Nhóm tự sinh bằng Qwen | Lớp AI (U không watermark, W có watermark) | 600 bài gốc × 2 = 1.200 bài |
| VietBinoculars, bài người + bài Sailor2 | Fine-tune mDeBERTa | 2.000 + 2.000 bài |
| FAIDSet, văn bản học thuật tiếng Việt nhãn Human | Đo báo nhầm khi đổi miền | 1.000 đoạn, xét tới 200 token |

- Tin tức VietBinoculars có bài đến tháng 7/2022, trước ChatGPT, nên nhãn "người viết" khá đáng tin.
- Nếu chạy thử cho thấy đủ thời gian, tăng lên 1.000 bài gốc (300 / 200 / 500).

### 6.2. Chia tập

| Tập | Human | Bài gốc để sinh AI | Dùng để |
|---|---|---|---|
| Train | 300 | 150 | Huấn luyện logistic regression |
| Dev | 1.000 | 100 | Chọn ngưỡng, chọn cấu hình |
| Test | 1.000 | 350 | Báo cáo kết quả, chỉ chạy khi đã chốt |

- Lấy nhiều bài người viết vì cần đo FPR 1%: trên 1.000 bài test, 1% là 10 bài.
- 4.000 bài fine-tune mDeBERTa **không được trùng** với 2.300 bài Human ở trên. Chia thêm 3.600 train / 400 validation.

### 6.3. Các bước xử lý

1. Chuẩn hoá NFC, xoá HTML và khoảng trắng thừa, lọc trùng.
2. Giữ bài có ít nhất 450 token theo tokenizer Qwen.
3. Chia tập **theo bài gốc**, trước khi sinh. Mọi biến thể của một bài nằm cùng một tập.
4. Dùng 50 token đầu làm gợi ý cho Qwen viết tiếp 400 token.
5. **Bỏ 50 token gợi ý** ở cả bài người và bài AI trước khi chấm.
6. Cắt mỗi bài thành 25, 50, 100, 200, 400 token.
7. Chặn token chữ Hán/Nhật/Hàn khi sinh, giống nhau cho U và W (Qwen đôi khi chèn chữ Hán). Ghi rõ trong phần Data của báo cáo.
8. Đọc tay mẫu nhỏ, loại bài lặp, lẫn chữ Hán hoặc sai ngôn ngữ. Một bản hỏng thì loại cả cặp U-W, và ghi tỷ lệ loại.

## 7. Mô hình và phương pháp

### 7.1. Sinh văn bản và watermark

- **Qwen2.5-3B-Instruct:** cùng họ với paper, vừa một GPU T4, có hỗ trợ tiếng Việt. Nếu quá khoảng 10% bài bị lỗi (mốc nhóm tự đặt), chuyển sang Qwen2.5-7B-Instruct 4-bit.
- **KGW:** tăng xác suất nhóm token "xanh". Cấu hình theo mặc định MarkLLM: γ = 0,5, δ = 2,0, z = 4.
- **EWD:** phát hiện có trọng số theo entropy, nhằm xử lý tốt hơn đoạn văn dễ đoán.
- **Chỉ sinh một bản W cho cả KGW và EWD.** Theo mã MarkLLM, hai cách này cùng cộng δ vào token xanh khi sinh, chỉ khác ở bước phát hiện. Chấm trên cùng văn bản còn công bằng hơn.
- Bản U và W dùng cùng mô hình, cùng gợi ý, cùng tham số sinh (temperature 0,8, top-p 0,9).
- **Không dùng ChatGPT hay API để sinh chính:** KGW và EWD phải can thiệp vào xác suất từng token.

### 7.2. Phát hiện tự động

| Bộ | Tương ứng trong paper | Cần train? |
|---|---|---|
| Binoculars, cặp PhoGPT-4B / PhoGPT-4B-Chat | Binoculars với Falcon-7B | Không, chỉ chọn ngưỡng |
| mDeBERTa-v3-base | MAGE | Có, fine-tune trên 4.000 bài có sẵn |

- mDeBERTa học từ bài Sailor2 rồi thi trên bài Qwen, tức là gặp mô hình lạ. Không tune lại trên bài Qwen.
- Khi fine-tune, cắt cả hai lớp về 25-400 token để mô hình không học mẹo theo độ dài.
- Không so thêm PhoBERT vì thiếu thời gian; ghi vào hướng phát triển.

### 7.3. ViGuard (phần của nhóm)

```
Văn bản
  → Chuẩn hoá Unicode (NFC, đổi ký tự giả về chữ Latin)
  → Điểm watermark (z) + điểm Binoculars + số token
  → Logistic regression
  → So với ngưỡng tại FPR 1%
  → Human / AI
```

- **Đặc trưng:** z, điểm Binoculars, log(số token), và tích của log(số token) với hai điểm trên.
- **Huấn luyện:** trên tập train với điểm EWD (thử thêm KGW), đặt trọng số cân bằng vì số bài Human nhiều hơn AI.
- **Baseline:** từng bộ riêng lẻ, và logistic regression **không có** độ dài (theo ý tưởng của arXiv 2508.13131).
- **Cẩn thận:** không dùng công cụ kiểu `unidecode` vì sẽ xoá dấu tiếng Việt.

## 8. Thực nghiệm

### 8.1. Các thí nghiệm

| Mã | Nội dung | Trả lời |
|---|---|---|
| E0 | Chạy thử 50 bài qua toàn bộ quy trình, đo tốc độ và chất lượng | Chốt quy mô |
| E1 | Văn bản sạch: mọi phương pháp × 5 độ dài | RQ1, RQ3 |
| E2 | Tấn công, có và không có chuẩn hoá | RQ2 |
| E3 | Bỏ lần lượt chuẩn hoá, độ dài, z, Binoculars khỏi ViGuard | RQ3 |
| E4 | Giữ ngưỡng tin tức, chạy trên FAIDSet | RQ4 |

### 8.2. Các tấn công

| Tấn công | Ví dụ | Chuẩn hoá cứu được? |
|---|---|---|
| Homoglyph | chữ `a` Latin → `а` Cyrillic | Dự kiến có |
| NFC → NFD | `ế` thành `e` + 2 dấu rời | Dự kiến có |
| Bỏ dấu | "được" → "duoc" | Không |
| Lỗi Telex | "được" → "dduwowcj" | Không |
| Diễn đạt lại (100 bài, tuỳ chọn) | Qwen2.5-7B-Instruct 4-bit viết lại | Không |

- Bốn tấn công đầu chạy trên 350 bài gốc test; ghi rõ tỷ lệ ký tự/từ bị sửa.
- Áp dụng tấn công ký tự cho **cả bài người viết** để biết chúng có làm tăng báo nhầm không.

### 8.3. Độ đo

| Độ đo | Ý nghĩa |
|---|---|
| **TPR@1%FPR** (chính) | Bắt được bao nhiêu bài AI khi chỉ cho phép báo nhầm 1% |
| AUROC | Khả năng phân tách, không phụ thuộc ngưỡng |
| FPR thực tế trên test | Ngưỡng chọn ở dev có còn đúng không |
| Perplexity, BERTScore | Watermark có làm giảm chất lượng văn bản không |

- Chọn ngưỡng trên dev, riêng cho từng phương pháp và độ dài, rồi giữ nguyên khi chạy test.
- Khoảng tin cậy 95% bằng bootstrap **theo bài gốc**.
- Không dùng SMOG, Flesch vì chúng thiết kế cho tiếng Anh.

### 8.4. Phân tích định tính

Đọc khoảng 50 lỗi, hai người gán nhãn độc lập: quá ngắn, văn khuôn mẫu, nhiều tên riêng hoặc số liệu, văn phong lạ, hỏng do tấn công. Chọn 3-4 ví dụ đưa vào báo cáo.

**Nếu ViGuard không thắng, vẫn báo cáo trung thực** và giải thích vì sao.

## 9. Bảng và hình cần có trong báo cáo

1. **Hình 1:** sơ đồ bài toán và ViGuard.
2. **Hình 2:** TPR@1%FPR theo số token, mỗi phương pháp một đường. Đây là hình quan trọng nhất.
3. **Bảng 1:** kết quả trên văn bản sạch.
4. **Bảng 2:** kết quả theo tấn công, trước và sau chuẩn hoá.
5. **Bảng 3 (nhỏ):** ablation và FPR khi đổi miền.

## 10. Phân công

| Thành viên | Vai trò chính | Tấn công phụ trách | Phần viết |
|---|---|---|---|
| Hoàng | Dữ liệu, đổi miền | Homoglyph | Problem, Data, Introduction |
| An | KGW, EWD | NFC → NFD | Method (watermark), Related Work, Conclusion |
| Khoa | Binoculars, mDeBERTa, ViGuard | Bỏ dấu | Method (tự động, ViGuard), Results |
| Nhân | Tấn công, độ đo, biểu đồ | Lỗi Telex | Results, Error analysis |

Cả bốn người cùng sinh văn bản, chấm điểm và gán nhãn lỗi, mỗi người 1/4.

## 11. Lịch làm việc

Lịch từng ngày và cách chia GPU nằm ở [TASKS.md](TASKS.md). Các mốc chính:

| Ngày | Mốc |
|---|---|
| 31/12 | Chạy thử 50 bài, chốt quy mô |
| 2/1 | Sinh xong và khoá dữ liệu |
| 3/1 | Kết quả theo độ dài |
| 4/1 | Xong tấn công, ablation; ngừng thí nghiệm |
| 5/1 | Bản nháp đủ các mục |
| 6/1 | Rút còn 4 trang, đóng gói |
| 7/1 | Nộp trước 18:00 |

## 12. Tài nguyên

- **Chỉ dùng Kaggle GPU T4 x2**, mỗi người một tài khoản của mình. Không dùng GPU máy cá nhân.
- Hạn mức khoảng 30 giờ/tuần/tài khoản; nhóm tự đặt trần 14 giờ/người/tuần.
- PhoGPT cần đăng nhập và đồng ý điều khoản trên Hugging Face; mỗi thành viên tự làm.
- Lưu kết quả sau mỗi 50 bài. Ghi lại seed, phiên bản mô hình và thư viện.

## 13. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| PhoGPT lỗi với thư viện mới | Cố định phiên bản cũ, hoặc thay bằng cặp Qwen2.5-1.5B và bản Instruct; ghi rõ là cùng họ với mô hình sinh |
| Sinh văn bản quá chậm | Giảm tiếp còn 400 bài gốc (100/50/250), giữ 2.300 bài người viết |
| Qwen 3B viết tiếng Việt kém | Lọc bài hỏng, hoặc dùng bản 7B 4-bit |
| Kết quả đẹp giả tạo | Kiểm tra trùng bài, cân bằng độ dài, không chọn cấu hình trên test |
| Thiếu thời gian | Cắt lần lượt: diễn đạt lại → FAIDSet → EWD |

**Không cắt:** lớp Human, khảo sát độ dài, bốn tấn công ký tự và ablation.

## 14. Phân bổ 4 trang báo cáo

| Phần | Số trang |
|---|---|
| Abstract + Introduction | 0,6 |
| Problem | 0,4 |
| Related Work | 0,3 |
| Method | 0,7 |
| Experimental Setup | 0,5 |
| **Results and Analysis** | **1,2** |
| Conclusion, tóm tắt phương pháp, link code/dữ liệu | 0,3 |

Prompt, cấu hình và ví dụ dài đưa vào Appendix.

## 15. Việc nhóm cần chốt

- [x] Hạn nộp: hết ngày 7/1/2027
- [x] Không dùng dự án Hán-Việt; lấy điểm cộng bằng dữ liệu tiếng Việt
- [ ] Đồng ý phân công
- [ ] Chốt quy mô tối 31/12, sau khi chạy thử 50 bài
- [ ] Kiểm tra giấy phép của từng mô hình và bộ dữ liệu

## 16. Tài liệu chính

- Uchendu (2026), paper được giao: `2026.acl-industry.9.pdf`
- Kirchenbauer et al. (2023), *A Watermark for Large Language Models* (KGW), ICML
- Lu et al. (2024), *An Entropy-based Text Watermarking Detection Method* (EWD), ACL
- Hans et al. (2024), *Spotting LLMs with Binoculars*, ICML: https://github.com/ahans30/Binoculars
- Li et al. (2024), *MAGE: Machine-generated Text Detection in the Wild*, ACL
- Pan et al. (2024), MarkLLM, EMNLP Demo: https://github.com/THU-BPM/MarkLLM
- VietBinoculars: https://arxiv.org/abs/2509.26189 (dữ liệu tin tức: https://doi.org/10.57967/hf/6233)
- *Improving Detection of Watermarked Language Models*: https://arxiv.org/abs/2508.13131
- ViDetect, *Vietnamese AI Generated Text Detection*: https://arxiv.org/abs/2405.03206
- FAIDSet: https://huggingface.co/datasets/ngocminhta/FAIDSet (bài báo: https://arxiv.org/abs/2505.14271)
- *Is Multilingual LLM Watermarking Truly Multilingual?*: https://arxiv.org/abs/2510.18019
- ACL template: https://github.com/acl-org/acl-style-files
