"""Làm sạch và chuẩn hoá. Không bao giờ được xoá dấu tiếng Việt."""
import re
import unicodedata

# Chữ Cyrillic/Hy Lạp trông giống chữ Latin
CONFUSABLES = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d", "ո": "n",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "У": "Y", "Х": "X", "І": "I",
    "ο": "o", "ν": "v", "Α": "A", "Β": "B", "Ο": "O",
}
_TABLE = str.maketrans(CONFUSABLES)
_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
# Chữ Hán, Kana, Hangul
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_VI = re.compile("[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.I)


def normalize(text):
    """Bước phòng thủ của ViGuard: bỏ ký tự ẩn, đổi ký tự giả, về NFC."""
    text = _ZERO_WIDTH.sub("", text)
    return unicodedata.normalize("NFC", text.translate(_TABLE))


def clean(text):
    """Làm sạch dữ liệu, áp dụng GIỐNG NHAU cho bài người và bài AI.

    Bài AI hay có xuống dòng và markdown, còn bài báo trong bộ dữ liệu thì không.
    Để nguyên thì bộ phân loại chỉ cần nhìn định dạng là đoán đúng.
    """
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = re.sub(r"<[^<>]{1,80}>", " ", text)
    text = re.sub(r"(?m)^\s*(#{1,6}\s+|[-*•]\s+|>\s+)", "", text)
    text = re.sub(r"\*\*|__|`", "", text)
    return re.sub(r"\s+", " ", text).strip()


def vietnamese_ratio(text):
    letters = [c for c in text if c.isalpha()]
    return len(_VI.findall(unicodedata.normalize("NFC", text))) / max(1, len(letters))


def quality_issue(text, min_words=60):
    """Trả về lý do loại bài, hoặc None nếu bài ổn."""
    words = text.split()
    if len(words) < min_words:
        return "too_short"
    if CJK.search(text):
        return "cjk"
    if vietnamese_ratio(text) < 0.10:
        return "not_vietnamese"
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    if len(set(grams)) / len(grams) < 0.70:
        return "repetitive"
    return None
