"""Tạo notebook sinh văn bản: python scripts/build_generate.py"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# G1: sinh văn bản, mỗi người một shard

| Người | `SHARD` |
|---|---|
| Hoàng | 0 |
| An | 1 |
| Khoa | 2 |
| Nhân | 3 |

1. Session options: Accelerator **GPU T4 x2**, Persistence **Files only**, bật Internet. Bước này chưa cần `HF_TOKEN`.
2. Sửa `SHARD` ở ô dưới, rồi bấm **Run All**. Không dùng Save & Run All vì hiện hay kẹt hàng chờ. Run All đôi khi tự dừng giữa chừng: nếu ô cuối chưa chạy thì bấm nút ▷ cạnh ô đó.
3. Giữ tab mở đến khi ô cuối in **ĐẠT**. Mỗi người sinh 500 bài, ước tính khoảng 0,4 giờ.
4. **Tải `viguard_s<SHARD>.zip`** ở mục Output bên phải, gửi cho Hoàng, rồi tắt phiên. **Tải ngay khi xong**: Kaggle tự ngắt phiên để không, và file có thể mất theo.

**Bị ngắt giữa chừng:** nếu phiên còn sống, bấm Run All lại, bài đã xong được bỏ qua. Nếu phiên đã mất, chỉ chạy tiếp được khi `/kaggle/working` còn file (Persistence), có bản sao lưu (`HF_BACKUP`) hoặc đã upload file `gen_s*.jsonl` vào mục Input.
""")
code("""
SHARD = None                         # 0 Hoàng | 1 An | 2 Khoa | 3 Nhân
HF_BACKUP = None                     # tuỳ chọn: "ten-cua-ban/viguard-data", cần HF_TOKEN quyền write
REPO = "github.com/conthonamanco/vietnamese-ai-text-detection"

assert SHARD in (0, 1, 2, 3), "Sửa SHARD thành số của bạn trước"
import glob, os, shutil, subprocess, sys, time, zipfile
from importlib.metadata import version
if HF_BACKUP:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

if not os.path.exists("/kaggle/working/viguard"):
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://{REPO}", "/kaggle/working/viguard"], check=True)
os.chdir("/kaggle/working/viguard")
os.environ["PYTHONPATH"] = "src"
OUT = "/kaggle/working/outputs"
os.makedirs(OUT, exist_ok=True)

gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()
print("\\n".join(gpus))
assert len(gpus) == 2, "Chưa chọn GPU T4 x2"
if int(version("transformers").split(".")[0]) >= 5:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46,<5"], check=True)
""")
md("## 1. Dữ liệu\n\nMỗi người tự tạo `docs.jsonl`. Lệnh sẽ **dừng** nếu bộ này khác bản của nhóm.")
code("""
subprocess.run([sys.executable, "-u", "-m", "viguard.data", "--docs-only", "--out", OUT], check=True)
for f in glob.glob(f"/kaggle/input/**/gen_s{SHARD}_*.jsonl", recursive=True):
    if not os.path.exists(f"{OUT}/{os.path.basename(f)}"):
        shutil.copy(f, OUT); print("Chạy tiếp từ", f)
""")
md("""
## 2. Sinh, đóng gói và kiểm tra

Chữ trên nền đỏ chỉ là cảnh báo. Chỉ gửi file khi cuối ô in **ĐẠT**, và **tải zip về ngay**. Đọc tay các bài in ra, thấy lạ thì báo nhóm.
""")
code("""
t = time.time()
extra = ["--push", HF_BACKUP] if HF_BACKUP else []
ps = [subprocess.Popen([sys.executable, "-u", "-m", "viguard.generate", "--docs", f"{OUT}/docs.jsonl", "--shard", str(SHARD),
                        "--out", f"{OUT}/gen_s{SHARD}_{g}.jsonl", "--part", str(g), "--parts", "2", *extra]) for g in (0, 1)]
assert [p.wait() for p in ps] == [0, 0], "Có tiến trình sinh bị lỗi. Xem log phía trên rồi chạy lại ô này"
print(f"{(time.time() - t) / 60:.1f} phút")

name = f"/kaggle/working/viguard_s{SHARD}.zip"
with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(glob.glob(f"{OUT}/gen_s{SHARD}_*.jsonl")):
        z.write(f, os.path.basename(f))

# Gom output rồi mới in, vì Kaggle có thể cắt mất phần cuối của tiến trình con
r = subprocess.run([sys.executable, "-m", "viguard.check_gen", "--docs", f"{OUT}/docs.jsonl",
                    "--gen", f"{OUT}/gen_s{SHARD}_*.jsonl", "--shard", str(SHARD)], capture_output=True, text=True)
print(r.stdout)
assert r.returncode == 0, r.stderr[-1500:]
print("TẢI VỀ NGAY:", name, os.path.getsize(name) // 1024, "KB")
""")

nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}}
out = Path(__file__).parents[1] / "notebooks" / "01_generate.ipynb"
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i}"
nbf.write(nb, out)
print(out)
