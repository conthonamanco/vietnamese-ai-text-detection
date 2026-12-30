"""Đọc/ghi JSONL có thể chạy tiếp khi phiên Kaggle bị ngắt."""
import json
import os
from pathlib import Path


def read_jsonl(path):
    """Đọc JSONL. Dòng cuối bị cắt dở do ngắt phiên thì bỏ qua."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if any(rest.strip() for rest in lines[i + 1:]):
                raise ValueError(f"{path}: dòng {i + 1} hỏng ở giữa file")
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def append_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def resume(path, keys):
    """Trả về tập khoá đã xong, đồng thời dọn dòng cuối bị cắt dở."""
    rows = read_jsonl(path)
    if rows:
        write_jsonl(path, rows)
    return {tuple(r[k] for k in keys) for r in rows}


def push(path, repo_id, token=None):
    """Đẩy một file lên kho dataset private trên Hugging Face."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(path), path_in_repo=Path(path).name,
                    repo_id=repo_id, repo_type="dataset")
