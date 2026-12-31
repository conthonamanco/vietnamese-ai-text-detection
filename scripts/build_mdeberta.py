"""Tạo notebook fine-tune mDeBERTa: python scripts/build_mdeberta.py"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Fine-tune mDeBERTa

Học từ 2.000 bài người viết và 2.000 bài Sailor2 có sẵn, không dùng bài Qwen. Chỉ **một người** chạy, rồi gửi trọng số cho cả nhóm.

1. Session options: Accelerator **GPU T4 x2**, Persistence **Files only**, bật Internet. Không cần `HF_TOKEN`.
2. Để `QUICK = True` chạy thử 100 bài trước. Ổn thì đổi thành `False` và chạy lại.
3. Bấm **Run All**. Nếu ô cuối chưa chạy thì bấm nút ▷ cạnh ô đó.
4. **Tải `mdeberta.zip` về ngay** rồi tắt phiên.

Muốn đo thêm trên bài Qwen (chỉ tập dev): upload `viguard_s*.zip` vào mục Input.
""")
code("""
QUICK = True
REPO = "github.com/conthonamanco/vietnamese-ai-text-detection"

import glob, os, shutil, subprocess, sys, time, zipfile
from importlib.metadata import version

if not os.path.exists("/kaggle/working/viguard"):
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://{REPO}", "/kaggle/working/viguard"], check=True)
subprocess.run(["git", "-C", "/kaggle/working/viguard", "pull", "-q"], check=True)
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
md("## 1. Dữ liệu")
code("""
subprocess.run([sys.executable, "-u", "-m", "viguard.data", "--out", OUT], check=True)
# Kaggle thường tự giải nén zip trong Input
for f in glob.glob("/kaggle/input/**/gen_s*.jsonl", recursive=True):
    shutil.copy(f, OUT)
for f in glob.glob("/kaggle/input/**/viguard_s*.zip", recursive=True):
    zipfile.ZipFile(f).extractall(OUT)
print("File Qwen:", sorted(os.path.basename(f) for f in glob.glob(f"{OUT}/gen_s*.jsonl")) or "không có, chỉ đo trên Sailor2")
""")
md("""
## 2. Fine-tune và đo

`valid_sailor2`: bài cùng nguồn với lúc học. `dev_qwen`: bài của mô hình lạ, đây mới là con số gần với kết quả của nhóm. Loss ra `nan` thì lệnh tự dừng.
""")
code("""
t = time.time()
ckpt = "/kaggle/working/mdeberta_quick" if QUICK else "/kaggle/working/mdeberta"
r = subprocess.Popen([sys.executable, "-u", "-m", "viguard.classifier", "--data", f"{OUT}/classifier.jsonl", "--out", ckpt,
                      "--docs", f"{OUT}/docs.jsonl", "--gen", f"{OUT}/gen_s*.jsonl", *(["--limit", "100"] if QUICK else [])])
assert r.wait() == 0, "Fine-tune bị lỗi, xem log phía trên"
print(open(f"{ckpt}/report.json", encoding="utf-8").read())
print(f"{(time.time() - t) / 60:.1f} phút")

if not QUICK:
    name = shutil.make_archive("/kaggle/working/mdeberta", "zip", ckpt)
    print("TẢI VỀ NGAY:", name, os.path.getsize(name) // 2**20, "MB")
""")

nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}}
out = Path(__file__).parents[1] / "notebooks" / "02_mdeberta.ipynb"
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i}"
nbf.write(nb, out)
print(out)
