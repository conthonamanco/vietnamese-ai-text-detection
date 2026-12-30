import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))


@pytest.fixture(scope="session")
def tok():
    """Tokenizer Qwen; đặt QWEN_TOK để dùng bản có sẵn trên máy."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.environ.get("QWEN_TOK", "Qwen/Qwen2.5-1.5B-Instruct"))


@pytest.fixture(scope="session")
def tiny():
    """Hàm tạo mô hình Qwen2 rất nhỏ, trọng số ngẫu nhiên."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    def make(vocab, seed=0):
        torch.manual_seed(seed)
        return Qwen2ForCausalLM(Qwen2Config(
            vocab_size=vocab, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2)).eval()

    return make
