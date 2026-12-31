"""Tạo notebook chấm điểm: python scripts/build_score.py"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Chấm điểm, mỗi người một shard

Mỗi người chấm **mọi thứ thuộc shard của mình**: bài sạch, 4 tấn công và FAIDSet, bằng KGW, EWD, Binoculars và mDeBERTa. Không phải chờ các shard khác.

1. Session options: Accelerator **GPU T4 x2**, Persistence **Files only**, bật Internet.
2. **Add-ons → Secrets:** bật `HF_TOKEN` (tài khoản đã được cấp quyền dùng PhoGPT-4B và PhoGPT-4B-Chat).
3. **Input → Upload** hai file: `viguard_s<SHARD>.zip` của bạn và `mdeberta.zip` nhóm gửi.
4. Sửa `SHARD`, bấm **Run All**. Nếu ô cuối chưa chạy thì bấm nút ▷ cạnh ô đó.
5. Khi hiện **ĐẠT**, tải `scores_s<SHARD>.zip` về ngay, gửi cho nhóm, rồi tắt phiên.

**Bị ngắt giữa chừng:** bấm Run All lại, bài đã chấm được bỏ qua.
""")
code("""
SHARD = None                         # 0 Hoàng | 1 An | 2 Khoa | 3 Nhân
REPO = "github.com/conthonamanco/vietnamese-ai-text-detection"

assert SHARD in (0, 1, 2, 3), "Sửa SHARD thành số của bạn trước"
import glob, hashlib, os, shutil, subprocess, sys, time, zipfile
from importlib.metadata import version
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

if not os.path.exists("/kaggle/working/viguard"):
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://{REPO}", "/kaggle/working/viguard"], check=True)
subprocess.run(["git", "-C", "/kaggle/working/viguard", "pull", "-q"], check=True)
os.chdir("/kaggle/working/viguard")
os.environ["PYTHONPATH"] = "src"
sys.path.insert(0, "src")
OUT = "/kaggle/working/outputs"
os.makedirs(OUT, exist_ok=True)

gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()
print("\\n".join(gpus))
assert len(gpus) == 2, "Chưa chọn GPU T4 x2"
if int(version("transformers").split(".")[0]) >= 5:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46,<5"], check=True)
""")
md("## 1. Chuẩn bị\n\nDừng ngay nếu thiếu file, sai shard, hoặc trọng số mDeBERTa khác bản của nhóm.")
code("""
from viguard import config as C

# Kaggle thường tự giải nén zip trong Input, nhưng không phải lúc nào cũng vậy
for f in glob.glob(f"/kaggle/input/**/viguard_s{SHARD}*.zip", recursive=True):
    zipfile.ZipFile(f).extractall(OUT)
for f in glob.glob(f"/kaggle/input/**/gen_s{SHARD}_*.jsonl", recursive=True):
    shutil.copy(f, OUT)
for f in glob.glob("/kaggle/input/**/mdeberta*.zip", recursive=True):
    zipfile.ZipFile(f).extractall("/kaggle/working/mdeberta")
assert glob.glob(f"{OUT}/gen_s{SHARD}_*.jsonl"), f"Chưa upload viguard_s{SHARD}.zip"

def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:16]
found = glob.glob("/kaggle/input/**/model.safetensors", recursive=True) + glob.glob("/kaggle/working/mdeberta/model.safetensors")
CKPT = next((os.path.dirname(f) for f in found if sha(f) == C.CLASSIFIER_SHA), None)
assert CKPT, "Chưa upload mdeberta.zip, hoặc trọng số khác bản của nhóm"
print("mDeBERTa:", CKPT)

def run(*args):
    subprocess.run([sys.executable, "-u", "-m", *map(str, args)], check=True)
run("viguard.data", "--out", OUT)
T = f"/kaggle/working/score_s{SHARD}"
run("viguard.check_gen", "--docs", f"{OUT}/docs.jsonl", "--gen", f"{OUT}/gen_s{SHARD}_*.jsonl", "--shard", SHARD)
run("viguard.texts", "--docs", f"{OUT}/docs.jsonl", "--gen", f"{OUT}/gen_s{SHARD}_*.jsonl", "--out", T,
    "--shard", SHARD, "--faid", f"{OUT}/faid.jsonl")
""")
md("""
## 2. Chấm, kiểm tra và đóng gói

Watermark và mDeBERTa chạy song song, mỗi bộ một GPU. Binoculars chạy sau vì cần cả hai GPU. Bảng in ra chỉ có tập **dev**. Cả ô mất khoảng 35 phút; Kaggle có thể không hiện dòng tiến độ, miễn biểu đồ GPU còn chạy là được.
""")
code("""
t = time.time()
def score(detector, gpus, *extra):
    return subprocess.Popen([sys.executable, "-u", "-m", "viguard.score", "--texts", f"{T}/texts_*.jsonl",
                             "--out", f"{T}/scores_{detector}.jsonl", "--detector", detector, *extra],
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus})
ps = [score("watermark", "0"), score("mdeberta", "1", "--checkpoint", CKPT)]
assert [p.wait() for p in ps] == [0, 0], "Có bộ chấm bị lỗi. Xem log phía trên rồi chạy lại ô này"
assert score("binoculars", "0,1").wait() == 0, "Binoculars bị lỗi. Xem log phía trên rồi chạy lại ô này"
print(f"{(time.time() - t) / 60:.1f} phút")

name = f"/kaggle/working/scores_s{SHARD}.zip"
with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(glob.glob(f"{T}/*.jsonl")):
        z.write(f, f"score_s{SHARD}/{os.path.basename(f)}")
r = subprocess.run([sys.executable, "-m", "viguard.check_scores", "--texts", f"{T}/texts_*.jsonl",
                    "--scores", f"{T}/scores_*.jsonl"], capture_output=True, text=True)
print(r.stdout)
assert r.returncode == 0, r.stderr[-1500:]
print("TẢI VỀ NGAY:", name, os.path.getsize(name) // 1024, "KB")
""")

nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}}
out = Path(__file__).parents[1] / "notebooks" / "03_score.ipynb"
for i, c in enumerate(nb.cells):
    c["id"] = f"cell-{i}"
nbf.write(nb, out)
print(out)
