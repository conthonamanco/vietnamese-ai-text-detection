"""Tạo notebook chạy thử: python scripts/build_pilot.py"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# G0: chạy thử 50 bài

**Trước khi chạy:**
1. Accelerator: **GPU T4 x2**. Bật Internet.
2. Vào trang `vinai/PhoGPT-4B` và `vinai/PhoGPT-4B-Chat` trên Hugging Face, đăng nhập và đồng ý điều khoản.
3. Add-ons → Secrets: thêm `HF_TOKEN` (quyền write nếu muốn sao lưu). Repo GitHub private thì thêm `GH_TOKEN`.
4. Đặt `QUICK = True` để thử 4 bài, chạy được rồi mới đổi thành `False` và bấm **Run All**. Save & Run All với T4 x2 hiện hay kẹt hàng chờ.
5. Tải thư mục `outputs` về (hoặc đặt `HF_BACKUP`) trước khi tắt phiên.
""")
code("""
QUICK = True                         # True: 4 bài. False: 50 bài
REPO = "github.com/conthonamanco/vietnamese-ai-text-detection"
HF_BACKUP = None                     # ví dụ "ten-cua-ban/viguard-data" (private)

import os, subprocess, sys, time
from kaggle_secrets import UserSecretsClient
def secret(name):
    try: return UserSecretsClient().get_secret(name)
    except Exception: return None
if secret("HF_TOKEN"): os.environ["HF_TOKEN"] = secret("HF_TOKEN")
else: print("THIẾU HF_TOKEN: sẽ không tải được PhoGPT")

gh = secret("GH_TOKEN")
url = f"https://x-access-token:{gh}@{REPO}" if gh else f"https://{REPO}"
if not os.path.exists("/kaggle/working/viguard"):
    r = subprocess.run(["git", "clone", "-q", "--depth", "1", url, "/kaggle/working/viguard"], capture_output=True, text=True)
    if r.returncode: raise RuntimeError("Không clone được repo. Kiểm tra REPO và GH_TOKEN.")
os.chdir("/kaggle/working/viguard")
os.environ["PYTHONPATH"] = "src"
sys.path.insert(0, "src")
OUT = "/kaggle/working/outputs"
""")
code("""
import torch, transformers
print(sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__)
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count() == 2, "Chưa chọn GPU T4 x2"
if int(transformers.__version__.split(".")[0]) >= 5:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46,<5"], check=True)
    print("Đã hạ transformers cho các lệnh bên dưới, không cần restart")

def run(*args):
    t = time.time()
    subprocess.run([sys.executable, "-u", "-m", *map(str, args)], check=True)
    print(f"--- {(time.time() - t) / 60:.1f} phút")
""")
md("## 1. Dữ liệu")
code("""
run("viguard.data", "--pilot", 4 if QUICK else 50, "--out", OUT)
""")
md("## 2. Sinh văn bản trên cả hai GPU\n\nGhi lại **token/giây của từng GPU** để chốt quy mô tối nay.")
code("""
t = time.time()
extra = ["--push", HF_BACKUP] if HF_BACKUP else []
ps = [subprocess.Popen([sys.executable, "-u", "-m", "viguard.generate", "--docs", f"{OUT}/pilot_docs.jsonl",
                        "--out", f"{OUT}/gen_pilot_{g}.jsonl", "--part", str(g), "--parts", "2", *extra]) for g in (0, 1)]
assert [p.wait() for p in ps] == [0, 0], "Có tiến trình sinh bị lỗi, xem log phía trên"
gen_minutes = (time.time() - t) / 60
print(f"{gen_minutes:.1f} phút")
""")
md("## 3. Tấn công và chấm điểm")
code("""
run("viguard.texts", "--docs", f"{OUT}/pilot_docs.jsonl", "--gen", f"{OUT}/gen_pilot_*.jsonl", "--out", OUT, "--attack-split", "pilot")
run("viguard.score", "--texts", f"{OUT}/texts_clean.jsonl", "--out", f"{OUT}/scores_clean_watermark.jsonl", "--detector", "watermark")
""")
code("""
run("viguard.score", "--texts", f"{OUT}/texts_clean.jsonl", "--out", f"{OUT}/scores_clean_binoculars.jsonl", "--detector", "binoculars")
""")
code("""
# Một tấn công để thử, tấn công còn lại chạy cùng cách
run("viguard.score", "--texts", f"{OUT}/texts_strip.jsonl", "--out", f"{OUT}/scores_strip_watermark.jsonl", "--detector", "watermark")
""")
md("## 4. Kiểm tra\n\nMong đợi: `W` có điểm kgw/ewd cao hơn hẳn `H` và `U`; `U` và `W` có điểm binoculars cao hơn `H`. "
   "Nếu binoculars ngược chiều hoặc bằng nhau thì **dừng lại và báo cả nhóm**.")
code("""
import glob
from viguard.evaluate import score_table
df = score_table([f"{OUT}/texts_clean.jsonl", f"{OUT}/texts_strip.jsonl"], glob.glob(f"{OUT}/scores_*.jsonl"))
cols = [c for c in ("kgw", "ewd", "binoculars") if c in df]   # thiếu HF_TOKEN thì chưa có binoculars
display(df.groupby(["attack", "normalized", "length", "version"])[cols].median().unstack().round(2))
""")
code("""
from viguard import config as C
from viguard.io_utils import read_jsonl
gens = [g for f in glob.glob(f"{OUT}/gen_pilot_*.jsonl") for g in read_jsonl(f)]
bad = read_jsonl(f"{OUT}/dropped.jsonl")
n_docs = len(read_jsonl(f"{OUT}/pilot_docs.jsonl"))
print(f"Bài gốc có bản hỏng: {len(bad)}/{n_docs}", bad[:5])
per_text = gen_minutes / len(gens)
for docs in (400, 600, 1000):
    print(f"{docs} bài gốc: khoảng {docs * 2 / C.N_SHARDS * per_text / 60:.1f} giờ GPU mỗi người (gồm cả thời gian tải mô hình)")
print("\\nĐỌC TAY các bài dưới đây:")
for g in gens[:6]:
    print(f"\\n[{g['version']}] {g['text'][:700]}")
""")

nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}}
out = Path(__file__).parents[1] / "notebooks" / "00_pilot.ipynb"
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i}"
nbf.write(nb, out)
print(out)
