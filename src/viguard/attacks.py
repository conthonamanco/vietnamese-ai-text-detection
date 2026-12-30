"""Bốn tấn công ký tự. Tất định theo (seed, khoá), chạy trên CPU."""
import hashlib
import random
import re
import unicodedata

HOMOGLYPHS = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у", "x": "х", "i": "і"}
_TONES = {"\u0300": "f", "\u0301": "s", "\u0309": "r", "\u0303": "x", "\u0323": "j"}
_SHAPES = {"\u0302": None, "\u0306": "w", "\u031b": "w"}  # mũ thì gõ lặp nguyên âm


def _rng(seed, key):
    return random.Random(int.from_bytes(hashlib.sha256(f"{seed}|{key}".encode()).digest()[:8], "big"))


def homoglyph(text, rng, rate=0.10):
    """Đổi một phần chữ Latin không dấu sang chữ Cyrillic trông giống hệt."""
    return "".join(HOMOGLYPHS[c] if c in HOMOGLYPHS and rng.random() < rate else c for c in text)


def nfd(text, rng=None, rate=1.0):
    """Tách dấu khỏi chữ. Nhìn không đổi nhưng token hoá khác hẳn."""
    return unicodedata.normalize("NFD", text)


def strip_diacritics(text, rng=None, rate=1.0):
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in text if not unicodedata.combining(c)))


def telex_word(word):
    """'được' -> 'dduwowcj': dấu thanh đặt cuối từ như khi quên bật bộ gõ."""
    out, tone = [], ""
    for ch in unicodedata.normalize("NFC", word):
        if ch in "đĐ":
            out.append("dd" if ch == "đ" else "DD")
            continue
        base, *marks = unicodedata.normalize("NFD", ch)
        out.append(base)
        for m in marks:
            if m in _TONES:
                tone = _TONES[m]
            elif m in _SHAPES:
                out.append(_SHAPES[m] or base.lower())
    return "".join(out) + tone


def telex(text, rng, rate=0.15):
    """Đổi một phần từ có dấu sang dạng gõ Telex thô."""
    def sub(m):
        w = m.group()
        return telex_word(w) if telex_word(w) != w and rng.random() < rate else w
    return re.sub(r"[^\W\d_]+", sub, unicodedata.normalize("NFC", text))


ATTACKS = {"homoglyph": homoglyph, "nfd": nfd, "strip": strip_diacritics, "telex": telex}


def attack(name, text, key, seed=42):
    return ATTACKS[name](text, _rng(seed, f"{name}|{key}"))
