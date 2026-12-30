import numpy as np
import pytest
import torch

from viguard import config as C
from viguard.binoculars import Binoculars
from viguard.data import build_classifier, build_docs, length_cuts, split_prompt
from viguard.generate import generate_batch
from viguard.texts import attack_rows, clean_rows
from viguard.watermark import GreenList, WatermarkProcessor, score_text, z_score

WORDS = ("thành phố người dân đường phố mưa lớn chính quyền địa phương cho biết trong những năm gần đây "
         "nhiều công trình được xây dựng nhằm phục vụ đời sống kinh tế giáo dục y tế môi trường").split()


def article(seed, n=600):
    rng = np.random.default_rng(seed)
    return " ".join(rng.choice(WORDS, n))


def test_cuts_follow_token_counts(tok):
    text = article(0)
    cuts = length_cuts(text, tok)
    assert list(cuts) == [str(n) for n in C.LENGTHS]
    for n, c in cuts.items():
        assert int(n) - 6 <= len(tok(text[:c], add_special_tokens=False)["input_ids"]) <= int(n)


def test_split_prompt(tok):
    text = article(1)
    prompt, rest = split_prompt(text, tok)
    assert f"{prompt} {rest}" == text
    assert split_prompt(article(1, 100), tok) is None


def test_docs_split_and_no_overlap_with_classifier(tok):
    rows = [(f"d{i}", article(i), article(i)[:50], article(1000 + i)) for i in range(60)]
    plan = {"human": {"train": 8, "dev": 12, "test": 20}, "base": {"train": 4, "dev": 4, "test": 8},
            "extra": {"train": 4, "dev": 4, "test": 4}}
    seen = set()
    docs = build_docs(rows, tok, seen, plan)
    assert len({d["doc_id"] for d in docs}) == 40
    assert [sum(d["shard"] == s and d["tier"] == "base" for d in docs) for s in range(4)] == [4, 4, 4, 4]
    clf = build_classifier(rows, seen, n_docs=10)
    assert len(clf) == 20 and not {c["doc_id"] for c in clf} & {d["doc_id"] for d in docs}


def test_green_list_half_and_reproducible():
    a, b = GreenList(1000), GreenList(1000, cache=1)
    assert int(a.mask(5).sum()) == 500
    assert torch.equal(a.mask(5), b.mask(5)) and not torch.equal(a.mask(5), a.mask(6))


def test_z_score_max_is_sqrt_t():
    assert z_score(torch.ones(100), 0.5) == pytest.approx(10.0)


def test_generated_watermark_is_detected(tok, tiny):
    model = tiny(len(tok))
    green = GreenList(len(tok))
    prompts = [article(3, 20), article(4, 35)]
    w = generate_batch(model, tok, prompts, WatermarkProcessor(green, delta=4.0), seed=1, new_tokens=90)
    u = generate_batch(model, tok, prompts, None, seed=1, new_tokens=90)
    for text, marked in [(t, True) for t in w] + [(t, False) for t in u]:
        s = score_text(text, {"100": len(text)}, tok, green, model)["100"]
        assert (s["kgw"] > 4) == marked and (s["ewd"] > 4) == marked


def test_one_pass_scores_match_separate_passes(tok, tiny):
    m1, m2, text = tiny(len(tok), 1), tiny(len(tok), 2), article(5)
    cuts = length_cuts(text, tok)
    bino, green = Binoculars(tok, m1, m2), GreenList(len(tok))
    together, wm = bino.score_text(text, cuts), score_text(text, cuts, tok, green, m1)
    for n, c in cuts.items():
        assert together[n]["binoculars"] == pytest.approx(bino.score_text(text[:c], {n: c})[n]["binoculars"], abs=1e-4)
        alone = score_text(text[:c], {n: c}, tok, green, m1)[n]
        assert wm[n]["kgw"] == pytest.approx(alone["kgw"]) and wm[n]["ewd"] == pytest.approx(alone["ewd"], abs=1e-3)


def test_attack_rows_reuse_scores(tok):
    docs = [{"doc_id": "a", "split": "test", "shard": 0, "human_text": article(6)}]
    gens = [{"doc_id": "a", "version": v, "text": article(7 + i)} for i, v in enumerate("UW")]
    rows, dropped = clean_rows(docs, gens, tok)
    assert len(rows) == 3 and not dropped
    for name in ("homoglyph", "nfd"):
        assert all(r["reuse_of"].endswith("|clean|0") for r in attack_rows(rows, name) if r["normalized"])
    for name in ("strip", "telex"):
        assert all(r["reuse_of"].endswith(f"|{name}|0") for r in attack_rows(rows, name) if r["normalized"])


def test_evaluation_pipeline():
    import pandas as pd

    from viguard.evaluate import add_fusion, evaluate, threshold_at_fpr

    rng = np.random.default_rng(0)
    rows = []
    for split, nh, na in (("train", 300, 150), ("dev", 1000, 100), ("test", 1000, 350)):
        for i in range(nh):
            for v in ("H", "W") if i < na else ("H",):
                for n in (25, 400):
                    s = v == "W"
                    rows.append(dict(uid="", doc_id=f"{split}{i}", version=v, split=split, attack="clean",
                                     normalized=False, length=n, ewd=rng.normal(s * n ** .5 / 5),
                                     binoculars=rng.normal(s * 2)))
    df = add_fusion(pd.DataFrame(rows))
    r = evaluate(df, "viguard").set_index("length")
    assert (r.fpr < 0.03).all() and r.tpr[400] > r.tpr[25]
    assert r.tpr[400] > evaluate(df, "binoculars", ci=False).set_index("length").tpr[400]
    assert all(lo <= t <= hi for (lo, hi), t in zip(r.tpr_ci, r.tpr))
    h = rng.normal(size=1000)
    assert (h > threshold_at_fpr(h)).mean() <= 0.01
