import unicodedata

import pytest

from viguard.attacks import ATTACKS, attack, telex_word
from viguard.io_utils import append_jsonl, read_jsonl, resume
from viguard.textnorm import clean, normalize, quality_issue

VI = "Sáng nay, mưa lớn khiến nhiều tuyến đường ở quận 7 ngập sâu, người dân phải dắt xe qua đoạn ngập."


@pytest.mark.parametrize("word,typed", [("được", "dduwowcj"), ("tiếng", "tieengs"), ("Việt", "Vieetj"),
                                        ("ăn", "awn"), ("Đường", "DDuwowngf"), ("xe", "xe")])
def test_telex(word, typed):
    assert telex_word(word) == typed


def test_attacks_change_text_and_are_deterministic():
    for name in ATTACKS:
        assert attack(name, VI * 5, "k") != VI * 5
        assert attack(name, VI * 5, "k") == attack(name, VI * 5, "k")


def test_attack_of_prefix_is_prefix_of_attack():
    text = VI * 5
    for name in ATTACKS:
        for cut in [i for i, c in enumerate(text) if c == " "][::9]:
            assert attack(name, text, "k").startswith(attack(name, text[:cut], "k"))


def test_normalize_undoes_unicode_attacks_only():
    assert normalize(attack("homoglyph", VI, "k")) == VI
    assert normalize(attack("nfd", VI, "k")) == VI
    assert normalize(attack("strip", VI, "k")) != VI
    assert normalize(attack("telex", VI * 5, "k")) != VI * 5


def test_normalize_keeps_vietnamese():
    letters = "ăâđêôơưẰẲẴẮẶấầẩẫậếềểễệốồổỗộớờởỡợứừửữựỳýỷỹỵ"
    assert normalize(letters) == letters


def test_clean_removes_format_shortcuts():
    assert clean("## Tiêu đề\n\n**Đậm** và\n- mục 1") == "Tiêu đề Đậm và mục 1"
    assert clean(unicodedata.normalize("NFD", "tiếng Việt")) == "tiếng Việt"


def test_quality_issue():
    varied = " ".join(f"{w}{i}" for i in range(6) for w in VI.split())
    assert quality_issue(varied) is None
    assert quality_issue(VI) == "too_short"
    assert quality_issue(varied + " 中文") == "cjk"
    assert quality_issue("the quick brown fox " * 30) == "not_vietnamese"
    assert quality_issue(VI * 10) == "repetitive"


def test_resume_drops_half_written_line(tmp_path):
    f = tmp_path / "a.jsonl"
    append_jsonl(f, [{"id": 1}, {"id": 2}])
    with open(f, "a", encoding="utf-8") as h:
        h.write('{"id": 3, "te')
    assert resume(f, ("id",)) == {(1,), (2,)}
    append_jsonl(f, [{"id": 3}])
    assert [r["id"] for r in read_jsonl(f)] == [1, 2, 3]
