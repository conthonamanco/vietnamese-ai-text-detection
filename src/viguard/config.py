"""Mọi hằng số dùng chung. Đổi ở đây, không ghi cứng trong notebook."""

SEED = 42
LENGTHS = (25, 50, 100, 200, 400)  # số token theo tokenizer Qwen

GEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
OBSERVER_MODEL = "vinai/PhoGPT-4B"
PERFORMER_MODEL = "vinai/PhoGPT-4B-Chat"
CLASSIFIER_MODEL = "microsoft/mdeberta-v3-base"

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

# Bài gốc để sinh AI. "base" sinh trước, "extra" chỉ sinh khi còn thời gian.
AI_BASE = {"train": 150, "dev": 100, "test": 350}
AI_EXTRA = {"train": 150, "dev": 100, "test": 150}
HUMAN = {"train": 300, "dev": 1000, "test": 1000}
N_SHARDS = 4

TARGET_FPR = 0.01
