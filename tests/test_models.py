import numpy as np
import pytest
import torch

from viguard import config as C
from viguard.binoculars import Binoculars
from viguard.data import build_classifier, build_docs, length_cuts, split_prompt
from viguard.generate import cjk_token_ids, generate_batch
from viguard.textnorm import CJK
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


def test_cjk_tokens_are_blocked_but_vietnamese_is_not(tok, tiny):
    banned = cjk_token_ids(tok)
    assert set(tok("经验和决心", add_special_tokens=False)["input_ids"]) <= set(banned)
    vi = tok("Người dân Việt Nam, đường phố: 2.000 đồng (khoảng 50%)!", add_special_tokens=False)["input_ids"]
    assert not set(vi) & set(banned)
    model, green = tiny(len(tok)), GreenList(len(tok))
    free = " ".join(generate_batch(model, tok, [article(6, 20)] * 2, None, seed=2, new_tokens=60))
    assert CJK.search(free)  # mô hình ngẫu nhiên, không chặn thì có chữ Hán
    for proc in (None, WatermarkProcessor(green)):
        for t in generate_batch(model, tok, [article(6, 20)] * 2, proc, seed=2, new_tokens=60, banned=banned):
            # chữ Hán ghép từ token lẻ byte vẫn có thể lọt, nhưng rất hiếm
            assert len(CJK.findall(t)) <= 1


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
            for v in "HUW" if i < na else "H":
                for n in (25, 400):
                    s = v == "W"
                    rows.append(dict(uid="", doc_id=f"{split}{i}", version=v, split=split, attack="clean",
                                     normalized=False, length=n, ewd=rng.normal(s * n ** .5 / 5),
                                     binoculars=rng.normal(2 * (v != "H")), mdeberta=rng.normal(v != "H")))
    df = add_fusion(pd.DataFrame(rows))
    r = evaluate(df, "viguard").set_index("length")
    assert (r.fpr < 0.03).all() and r.tpr[400] > r.tpr[25]
    assert r.tpr[400] > evaluate(df, "binoculars", ci=False).set_index("length").tpr[400]
    assert all(lo <= t <= hi for (lo, hi), t in zip(r.tpr_ci, r.tpr))
    u = {d: evaluate(df, d, "U", ci=False).set_index("length").tpr[400] for d in ("viguard", "first_design", "ewd")}
    assert u["viguard"] > u["first_design"] and u["viguard"] > u["ewd"]
    h = rng.normal(size=1000)
    assert (h > threshold_at_fpr(h)).mean() <= 0.01


def test_mpt_bias_is_restored(tmp_path):
    """PhoGPT có bias nhưng bản MPT của transformers bỏ qua; load_lm phải nạp lại đúng."""
    import torch
    from transformers import MptConfig, MptForCausalLM

    from viguard.binoculars import load_lm

    torch.manual_seed(0)
    m = MptForCausalLM(MptConfig(d_model=32, n_heads=4, n_layers=2, vocab_size=50, max_seq_len=64)).eval()
    n = 0
    for mod in m.modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.LayerNorm)) and mod is not m.lm_head:
            size = mod.out_features if isinstance(mod, torch.nn.Linear) else mod.normalized_shape[0]
            mod.bias = torch.nn.Parameter(torch.randn(size))
            n += 1
    assert n == 2 * 6 + 1
    m.save_pretrained(tmp_path)
    x = torch.arange(10)[None]
    with torch.no_grad():
        want, got = m(x).logits, load_lm(str(tmp_path), "cpu", torch.float32)(x).logits
    assert torch.allclose(want, got, atol=1e-5)


def test_check_gen_accepts_complete_shard_and_reports_problems(tok, monkeypatch):
    from viguard import check_gen

    monkeypatch.setattr(check_gen, "quality_issue", lambda t: "cjk" if CJK.search(t) else None)
    monkeypatch.setattr(check_gen, "score_text", lambda t, c, *_: {"100": {"kgw": 5.0 if t.startswith("dấu") else 0.0}})
    docs = [{"doc_id": f"d{i}", "tier": "base", "shard": i % 2} for i in range(40)]
    docs.append({"doc_id": "h", "tier": "human_only", "shard": 0})
    gens = [{"doc_id": f"d{i}", "version": v, "text": ("dấu " if v == "W" else "") + article(i, 300)}
            for i in range(0, 40, 2) for v in ("U", "W")]
    run = lambda g: check_gen.check(docs, g, 0, tok, None)[1]
    assert run(gens) == []
    assert "thiếu 1/40" in run(gens[1:])[0]
    assert "lặp" in run(gens + gens[:1])[0]
    assert "không thuộc shard" in run(gens + [{**gens[0], "doc_id": "d1"}])[0]
    assert "10%" in run([{**g, "text": g["text"] + " 经验"} if i < 6 else g for i, g in enumerate(gens)])[0]
    assert "watermark" in run([{**g, "text": g["text"].replace("dấu", "chữ", 1)} for g in gens])[0]


def test_failed_backup_does_not_stop_generation(monkeypatch, capsys):
    from viguard import generate

    def boom(*_):
        raise OSError("mất mạng")

    monkeypatch.setattr(generate, "push", boom)
    generate.backup("gen.jsonl", "x/y")
    assert "chưa sao lưu" in capsys.readouterr().out


def test_fingerprint_changes_with_content():
    from viguard.data import fingerprint

    docs = [{"doc_id": "1", "shard": 0}]
    assert fingerprint(docs) == fingerprint([{"shard": 0, "doc_id": "1"}])
    assert fingerprint(docs) != fingerprint([{"doc_id": "1", "shard": 1}])


def test_classifier_trains_saves_and_reports(tok, tmp_path, monkeypatch):
    from viguard import classifier as K  # nạp trước để có bản vá torch.jit

    from transformers import AutoModelForSequenceClassification, DebertaV2Config

    base, out = tmp_path / "base", tmp_path / "out"
    AutoModelForSequenceClassification.from_config(DebertaV2Config(
        vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        type_vocab_size=0, relative_attention=True, position_biased_input=False)).save_pretrained(base)
    tok.save_pretrained(base)
    rows = [{"split": s, "label": i % 2, "text": article(i, 400) if i % 2 else " ".join(["mưa"] * 400)}
            for s, n in (("train", 8), ("valid", 4)) for i in range(n)]
    K.train(rows, out, model_name=str(base), epochs=1, batch=4, micro=3)
    docs = [{"doc_id": f"{s}{i}", "split": s, "shard": 0, "human_text": article(i, 420)}
            for s in ("dev", "test") for i in range(2)]
    gens = [{"doc_id": d["doc_id"], "version": v, "text": article(50 + i, 420)}
            for i, d in enumerate(docs) for v in "UW"]
    monkeypatch.setattr("viguard.data.load_tokenizer", lambda: tok)
    res = K.report(out, rows, docs, gens)
    assert set(res["valid_sailor2"]) == {f"{n} từ" for n in K.WORDS}
    assert res["dev_qwen"]["số bài gốc"] == 2  # không đụng tới tập test
    assert all(0 <= v <= 1 for k, v in res["dev_qwen"].items() if k != "số bài gốc")


def test_check_scores_finds_missing_and_reversed():
    import pandas as pd

    from viguard.check_scores import check

    rows = [{"uid": f"{i}{v}", "split": "dev", "attack": "clean", "version": v, "length": 400,
             "kgw": 5.0 * (v == "W") + i / 100, "binoculars": -1.0 * (v == "H") + i / 100}
            for i in range(10) for v in "HUW"]
    df = pd.DataFrame(rows)
    assert check(df, ("kgw", "binoculars"))[1] == []
    assert "ngược chiều" in check(df.assign(binoculars=-df.binoculars), ("kgw", "binoculars"))[1][0]
    df.loc[0, "kgw"] = None
    assert "thiếu 1/30" in check(df, ("kgw", "binoculars"))[1][0]


def test_faid_rows_have_cuts_and_shards(tok):
    from viguard.texts import faid_rows

    rows = faid_rows([{"doc_id": f"faid-{i}", "text": article(i, 200)} for i in range(5)], tok)
    assert [r["shard"] for r in rows] == [0, 1, 2, 3, 0]
    assert all(len(r["text"]) == max(r["cuts"].values()) and "400" not in r["cuts"] for r in rows)


def fake_scores(shards=range(4), test_human=1000):
    """Bảng điểm giả đủ mọi tập, tấn công và FAIDSet."""
    import pandas as pd

    rng, rows = np.random.default_rng(0), []

    def add(doc, i, split, version, atk="clean", norm=False, lengths=(25, 50, 100, 200, 400)):
        for n in lengths:
            up = n ** .5 / 3
            rows.append(dict(uid=f"{doc}|{version}|{atk}|{int(norm)}", doc_id=doc, version=version, split=split, attack=atk,
                             normalized=norm, length=n, shard=i % 4, kgw=rng.normal(up * (version == "W")),
                             ewd=rng.normal(up * (version == "W")), binoculars=rng.normal(up * (version != "H")),
                             mdeberta=rng.normal(up * (version != "H"))))

    for split, nh, na in (("train", 300, 300), ("dev", 1000, 200), ("test", test_human, 100)):
        for i in range(nh):
            for v in "HUW" if i < na else "H":
                add(f"{split}{i}", i, split, v)
                if split == "test" and i < na:
                    for atk in ("homoglyph", "nfd", "strip", "telex"):
                        for norm in (False, True):
                            add(f"{split}{i}", i, split, v, atk, norm)
    for i in range(200):
        add(f"faid{i}", i, "faid", "H", lengths=(25, 50, 100, 200))
    df = pd.DataFrame(rows)
    return df[df.shard.isin(shards)].reset_index(drop=True)


def test_report_opens_test_only_with_all_shards():
    import pandas as pd

    from viguard.report import problems

    full = fake_scores()
    assert not problems(full, final=True)
    one = full[full.shard == 2]
    assert not problems(one, final=False)
    assert any("thiếu shard [0, 1, 3]" in e for e in problems(one, final=True))
    assert any("trùng" in e for e in problems(pd.concat([one, one]), final=False))


def test_report_writes_tables_and_figure(tmp_path):
    from viguard.report import build

    m, diff = build(fake_scores(), str(tmp_path / "final"))
    names = {p.name for p in (tmp_path / "final").iterdir()}
    assert {"metrics.csv", "false_alarms.csv", "viguard_gain.csv", "watermark_gap.csv", "median_scores.csv", "fig_length.pdf", "table_clean.tex",
            "table_attack_tpr.tex", "table_attack_fpr.tex", "table_attack_tpr_unwatermarked.tex", "summary.csv", "table_summary.tex", "table_ablation.tex", "table_domain.tex"} <= names
    assert "--" not in (tmp_path / "final/table_attack_tpr.tex").read_text(encoding="utf-8")
    assert len(m) == 2 * 10 * 45 and all(lo <= d <= hi for (lo, hi), d in zip(diff.diff_ci, diff["diff"]))
    m, _ = build(fake_scores([2]), str(tmp_path / "dev"), split="dev")
    assert set(m.attack) == {"clean"} and not (tmp_path / "dev/false_alarms.csv").exists()


def test_watermark_gap_and_medians():
    import pandas as pd

    from viguard.evaluate import median_scores, watermark_gap

    row = lambda doc, split, v, s: dict(doc_id=doc, split=split, version=v, attack="clean", normalized=False, length=25, x=s)
    rows = [row(f"d{i}", "dev", "H", i / 100) for i in range(100)]
    for i in range(20):  # U luôn vượt ngưỡng, W chỉ vượt ở một phần tư số bài
        rows += [row(f"t{i}", "test", "U", 5.0), row(f"t{i}", "test", "W", 5.0 if i < 5 else -5.0)]
    df = pd.DataFrame(rows + [row("lone", "test", "U", 5.0)])  # bài thiếu bản W bị bỏ
    g = watermark_gap(df, "x").iloc[0]
    assert g["diff"] == 0.75 and g.n == 20 and g.diff_ci[0] < 0.75 < g.diff_ci[1]
    assert median_scores(df, ["x"]).set_index("version").x.to_dict() == {"U": 5.0, "W": -5.0}
