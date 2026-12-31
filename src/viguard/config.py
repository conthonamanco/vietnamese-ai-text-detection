"""Mọi hằng số dùng chung. Đổi ở đây, không ghi cứng trong notebook."""

SEED = 42
LENGTHS = (25, 50, 100, 200, 400)  # số token theo tokenizer Qwen

GEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
OBSERVER_MODEL = "vinai/PhoGPT-4B"
PERFORMER_MODEL = "vinai/PhoGPT-4B-Chat"
CLASSIFIER_MODEL = "microsoft/mdeberta-v3-base"
CLASSIFIER_SHA = "539a85ea5da25416"  # trọng số cả nhóm dùng chung (sha256 của model.safetensors)

NEWS_REPO = "trieunh/vietnamese.human.ai.news.sets"
FAID_REPO = "ngocminhta/FAIDSet"

PROMPT_TOKENS = 50
NEW_TOKENS = 400
# Dùng y hệt cho bản có và không có watermark
GEN_KWARGS = dict(do_sample=True, temperature=0.8, top_p=0.9, top_k=0, repetition_penalty=1.05)

# Giống cấu hình mặc định KGW/EWD của MarkLLM
WM_GAMMA = 0.5
WM_DELTA = 2.0
WM_KEY = 15485863

# 1.000 bài gốc để sinh AI (chốt 31/12 sau chạy thử). "extra" để dành nếu cần sinh thêm.
AI_BASE = {"train": 300, "dev": 200, "test": 500}
AI_EXTRA = {"train": 0, "dev": 0, "test": 0}
HUMAN = {"train": 300, "dev": 1000, "test": 1000}
N_SHARDS = 4
# Đổi seed, quy mô hoặc cách lọc thì phải tính lại (data.fingerprint)
DOCS_FINGERPRINT = "8f254fcdc4f0e17e"

TARGET_FPR = 0.01
