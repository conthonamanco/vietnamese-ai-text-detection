# Quy tắc làm việc

## Nhánh và pull request

1. **Không push thẳng lên `main`.** Mọi thay đổi đi qua pull request (PR).
2. Tạo nhánh mới từ `main` mới nhất, đặt tên `<loại>/<mô-tả-ngắn>`:

   | Loại | Dùng khi | Ví dụ |
   |---|---|---|
   | `feat` | thêm chức năng | `feat/mdeberta-notebook` |
   | `fix` | sửa lỗi | `fix/telex-attack` |
   | `exp` | thí nghiệm, kết quả | `exp/length-curve` |
   | `docs` | tài liệu, báo cáo | `docs/method-section` |

3. Mỗi PR làm **một việc**, càng nhỏ càng tốt.
4. Không cần người khác duyệt. Người mở PR tự xem lại thay đổi, kiểm thử qua hết thì tự merge.
5. Merge bằng *Squash and merge*, xong thì xoá nhánh.
6. Không force push lên `main` hoặc nhánh người khác đang dùng.

```bash
git switch main && git pull
git switch -c feat/ten-viec
# sửa code, chạy pytest tests
git add <các file đã sửa>
git commit -m "Add mDeBERTa notebook"
git push -u origin feat/ten-viec    # rồi mở PR trên GitHub
```

## Commit

- Viết bằng tiếng Anh, bắt đầu bằng động từ: `Add ...`, `Fix ...`, `Update ...`.
- Xem lại `git diff` trước khi commit, không dùng `git add .` khi chưa kiểm tra.

## Code

- Chạy `pytest tests` và phải qua hết trước khi mở PR. Sửa lỗi thì thêm kiểm thử cho lỗi đó.
- Hằng số dùng chung đặt trong `src/viguard/config.py`, không ghi cứng trong notebook.
- Không sửa trực tiếp file `.ipynb`. Sửa `scripts/build_*.py` rồi chạy lại để tạo notebook.
- Notebook đưa lên phải **xoá hết output**.

## Dữ liệu và thí nghiệm

- **Đổi seed, quy mô, cách lọc hoặc cách chia tập phải được cả nhóm đồng ý**, vì văn bản đã sinh sẽ không còn dùng được.
- Chọn ngưỡng và cấu hình trên tập dev. **Tập test chỉ dùng để báo cáo.**
- Mỗi con số trong báo cáo phải chạy lại được từ code trên `main`.

## Bảo mật

- **Không commit token, mật khẩu, file `.env`.** Token chỉ để trong Kaggle Secrets. Lỡ commit thì thu hồi token ngay, vì xoá file vẫn còn trong lịch sử git.
- Không commit dữ liệu đầy đủ, trọng số mô hình, PDF của đề bài và paper. Repo này công khai.
