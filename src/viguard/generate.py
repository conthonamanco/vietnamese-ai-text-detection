"""Sinh hai bản cho mỗi bài gốc: U (không watermark) và W (có watermark)."""
import argparse
import hashlib
import time

import torch
from transformers import AutoModelForCausalLM, LogitsProcessorList

from . import config as C
from .data import load_tokenizer
from .io_utils import append_jsonl, pull, push, read_jsonl, resume
from .textnorm import CJK, clean
from .watermark import GreenList, WatermarkProcessor

SYSTEM = "Bạn là phóng viên báo điện tử Việt Nam. Bạn chỉ viết bằng tiếng Việt."
USER = ("Viết một bài báo hoàn chỉnh khoảng 600 từ, bắt đầu đúng bằng đoạn sau. "
        "Viết văn xuôi liền mạch, không dùng tiêu đề, danh sách hay ký hiệu markdown.\n\n{prompt}")


def cjk_token_ids(tok):
    """Token chứa chữ Hán/Nhật/Hàn. Qwen đôi khi chèn chữ Hán vào văn bản tiếng Việt.

    Chữ bị tách thành token lẻ byte thì không chặn được ở đây, quality_issue sẽ loại sau.
    """
    return [i for i, s in enumerate(tok.batch_decode([[i] for i in range(len(tok))])) if CJK.search(s)]


def backup(path, repo_id):
    """Sao lưu hỏng thì chỉ cảnh báo: file vẫn còn trong phiên, không đáng để dừng việc sinh."""
    try:
        push(path, repo_id)
    except Exception as e:
        print(f"CẢNH BÁO: chưa sao lưu được {path} ({type(e).__name__}). Nhớ tải file về.", flush=True)


def build_prompt(tok, prompt):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(prompt=prompt)}]
    # Đặt sẵn đoạn mở đầu vào câu trả lời để mô hình viết tiếp ngay
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prompt


@torch.no_grad()
def generate_batch(model, tok, prompts, processor=None, seed=0, new_tokens=C.NEW_TOKENS, banned=None):
    tok.padding_side = "left"
    enc = tok([build_prompt(tok, p) for p in prompts], return_tensors="pt", padding=True,
              add_special_tokens=False).to(model.device)
    torch.manual_seed(seed)
    # Sinh dư một ít vì làm sạch và cắt theo từ sẽ mất vài token
    out = model.generate(**enc, min_new_tokens=new_tokens + 30, max_new_tokens=new_tokens + 30,
                         logits_processor=LogitsProcessorList([processor] if processor else []),
                         suppress_tokens=banned or None,  # chặn trước khi lấy mẫu, giống nhau cho U và W
                         pad_token_id=tok.pad_token_id, **C.GEN_KWARGS)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--docs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=None)
    p.add_argument("--tier", default="base")
    p.add_argument("--part", type=int, default=0, help="GPU thứ mấy")
    p.add_argument("--parts", type=int, default=1, help="tổng số GPU")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--model", default=C.GEN_MODEL)
    p.add_argument("--push", default=None, help="kho Hugging Face private để sao lưu")
    a = p.parse_args()

    docs = [d for d in read_jsonl(a.docs) if d["tier"] == a.tier and (a.shard is None or d["shard"] == a.shard)]
    docs = docs[a.part::a.parts]
    if a.push and pull(a.out, a.push):
        print(f"[GPU {a.part}] đã lấy lại bản sao lưu", flush=True)
    done = resume(a.out, ("doc_id", "version"))
    todo = [(d, v) for v in ("U", "W") for d in docs if (d["doc_id"], v) not in done]
    print(f"[GPU {a.part}] còn {len(todo)} bài, đã xong {len(done)}", flush=True)
    if not todo:
        return

    tok = load_tokenizer(a.model)
    device = f"cuda:{a.part}" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(device).eval()
    processor = WatermarkProcessor(GreenList(model.config.vocab_size))

    banned = cjk_token_ids(tok)
    print(f"[GPU {a.part}] chặn {len(banned)} token chữ Hán/Nhật/Hàn", flush=True)

    start, made, since_push = time.time(), 0, 0
    for version in ("U", "W"):
        part = [d for d, v in todo if v == version]
        for i in range(0, len(part), a.batch):
            chunk = part[i:i + a.batch]
            key = f"{C.SEED}|{version}|{chunk[0]['doc_id']}"
            seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
            raw = generate_batch(model, tok, [d["prompt"] for d in chunk], processor if version == "W" else None, seed, banned=banned)
            append_jsonl(a.out, [{"doc_id": d["doc_id"], "version": version, "model": a.model, "seed": seed,
                                  "text": clean(t), "raw_text": t} for d, t in zip(chunk, raw)])
            made += len(chunk)
            since_push += len(chunk)
            rate = made * (C.NEW_TOKENS + 30) / (time.time() - start)
            print(f"[GPU {a.part}] {made}/{len(todo)} | {rate:.1f} token/giây", flush=True)
            if a.push and since_push >= 48:
                backup(a.out, a.push)
                since_push = 0
    if a.push:
        backup(a.out, a.push)


if __name__ == "__main__":
    main()
