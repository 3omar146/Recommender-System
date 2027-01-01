"""Quick checks for the parts that are easy to break.   Run:  python -m pytest tests -q"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
import evaluate  # noqa: E402
import prepare_data  # noqa: E402
import recommend  # noqa: E402
import tracking  # noqa: E402
import train_hmm  # noqa: E402


def test_clean_text():
    assert common.clean_text("Cr\u00e8me <b>Br\u00fbl\u00e9e</b>  Mix") == "creme brulee mix"
    assert common.clean_text("Nice.\u00c3\u201a\u00c2\u00a0 For Beauty tips, tricks & more visit https://x.y/") == "nice."
    assert common.clean_text("Good tea. EAN Code: 123 Address: Bangalore") == "good tea."


def test_empty_and_unknown_text_become_one_unknown_word():
    ids = common.to_ids(["", "zzzz"], {"tea": 2}, 4)
    assert ids.tolist() == [[common.UNK, 0, 0, 0], [common.UNK, 0, 0, 0]]


def test_labels_never_get_into_the_text():
    n = 60
    raw = pd.DataFrame({"product": [f"item {i}" for i in range(n)], "category": "SecretCat", "sub_category": "SecretSub",
                        "type": "SecretType", "description": [f"unique words number {'abcdefghij'[i % 10] * (i + 1)}" for i in range(n)]})
    df = prepare_data.clean(raw, log=lambda *_: None)
    assert len(df) == n and not df["text"].str.contains("secret").any()


def test_copied_descriptions_are_dropped_before_splitting():
    raw = pd.DataFrame({"product": ["a one", "b two"] * 20, "category": "c", "sub_category": "s", "type": "t",
                        "description": [f"same long description {i // 2}" for i in range(40)]})
    df = prepare_data.clean(raw, log=lambda *_: None)
    assert df["clean_desc"].is_unique


def products_for(types_train, types_val):
    return pd.DataFrame({"type": types_train + types_val, "split": ["train"] * len(types_train) + ["val"] * len(types_val)})


def test_precision_at_10():
    products = products_for(["tea"] * 10 + ["soap"] * 10 + ["rare"], ["tea", "rare"])
    perfect = np.array([[1.0] * 10 + [0.0] * 11, [0.0] * 21])
    result = evaluate.evaluate(perfect, "val", products=products)
    assert result == {"precision": 1.0, "queries": 1, "skipped": 1}      # "rare" has fewer than 10 train products
    half = np.array([[1.0] * 5 + [0.0] * 5 + [1.0] * 5 + [0.0] * 6, [0.0] * 21])
    assert evaluate.evaluate(half, "val", products=products)["precision"] == 0.5


def test_combine_is_a_weighted_average_of_the_two_families():
    s = {"rnn": np.array([[1.0]]), "hmm": np.array([[0.0]]), "sbert": np.array([[1.0]]), "tfidf": np.array([[1.0]])}
    assert recommend.combine(s, 0.4)[0, 0] == pytest.approx(0.4 * 0.5 + 0.6 * 1.0)
    assert recommend.combine({"sbert": np.array([[0.7]])}, 0.4)[0, 0] == pytest.approx(0.7)


def test_scale_handles_a_row_of_zeros():
    assert recommend.scale(np.zeros((1, 3))).tolist() == [[0, 0, 0]]


def test_models_learn_types_from_train_products_only():
    products = pd.DataFrame({"type": ["tea", "soap", "tea", "secret"], "split": ["train", "train", "val", "test"]})
    labels, y = common.labels_of(products)
    assert labels.tolist() == ["soap", "tea"] and y.tolist() == [1, 0, 1, -1]


def test_same_guesses_give_similarity_one():
    v = common.guesses_to_vectors(np.array([[0.9, 0.1, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 1.0]]))
    s = common.similarity(v, v)
    assert s[0, 1] == pytest.approx(1) and s[0, 2] == pytest.approx(0)


def test_our_hmm_scores_match_hmmlearn():
    hmm = pytest.importorskip("hmmlearn.hmm")
    rng = np.random.default_rng(0)
    start, move, emit = rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3), 3), rng.dirichlet(np.ones(12), 3)
    model = hmm.CategoricalHMM(3, n_features=12)
    model.startprob_, model.transmat_, model.emissionprob_ = start, move, emit
    words = np.zeros((4, 9), dtype=int)
    for i, length in enumerate((9, 5, 1, 7)):
        words[i, :length] = rng.integers(1, 12, length)
    ours = train_hmm.score(words, start[None], move[None], emit[None])[:, 0]
    theirs = [model.score(w[w > 0][:, None]) / (w > 0).sum() for w in words]
    assert np.allclose(ours, theirs, atol=1e-5)


def test_padding_does_not_change_the_rnn_vector():
    torch = pytest.importorskip("torch")
    import train_rnn
    for cell in train_rnn.CELLS:
        torch.manual_seed(0)
        model = train_rnn.TextModel(cell, vocab_size=20, n_labels=3).eval()
        short, long = torch.tensor([[4, 5, 6]]), torch.tensor([[4, 5, 6, 0, 0, 0]])
        with torch.no_grad():
            assert torch.allclose(model.encode(short), model.encode(long), atol=1e-5), cell


def test_downloads_stay_inside_the_project():
    for bad in ("../x", "artifacts/../../x", "/etc/passwd", "src/common.py", "artifacts/..\\x", "artifacts/C:x"):
        with pytest.raises(ValueError):
            tracking._safe_target(bad)
    assert tracking._safe_target("artifacts/rnn.pt") == common.ART_DIR / "rnn.pt"


def test_a_judged_sheet_is_never_replaced(tmp_path, monkeypatch):
    head, blank = "search,rank,product,theme,good_1_or_0", 'green tea,1,Green Tea,"Tea, green, bags",'
    new = {"results/judge_20_searches.csv": (head + "\n" + blank).encode(), "results/results.csv": b"new numbers"}
    entries = {name: {"md5": hashlib.md5(data).hexdigest(), "size": len(data)} for name, data in new.items()}
    monkeypatch.setattr(tracking, "RES_DIR", tmp_path)
    monkeypatch.setattr(tracking, "connect", lambda: True)
    monkeypatch.setattr(tracking, "_bucket", lambda: None)
    monkeypatch.setattr(tracking, "_remote_manifest", lambda client: {"files": entries})
    monkeypatch.setattr(tracking, "_fetch", lambda client, name, part, entry: part.write_bytes(new[name]))
    sheet, table = tmp_path / common.JUDGE_SHEET, tmp_path / "results.csv"

    for ending in ("1", "0"):                                # filled in: keep it, but still update the rest
        for text in (blank + ending, (blank + ending).replace(",", ";"), blank + "\n" + blank + ending):
            sheet.write_text(head + "\n" + text, encoding="utf-8-sig")
            table.write_text("old numbers")
            before = sheet.read_bytes()
            assert tracking.download(everything=False)
            assert sheet.read_bytes() == before and table.read_bytes() == b"new numbers"

    sheet.write_text(head + "\n" + blank.replace("Green Tea", "Old Tea"), encoding="utf-8-sig")
    assert tracking.download(everything=False)               # still empty: get the new one
    assert sheet.read_bytes() == new["results/judge_20_searches.csv"]


def test_notebooks_carry_the_latest_code():
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            text = "".join(cell["source"])
            if text.startswith("%%writefile src/"):
                first, body = text.split("\n", 1)
                source = (ROOT / first.split()[1]).read_text(encoding="utf-8").rstrip()
                assert body == source, f"{path.name} is out of date. Run: python tools/build_notebooks.py"


@pytest.mark.skipif(not (common.ART_DIR / "weights.json").exists(), reason="needs trained models")
def test_typed_text_gives_the_same_vector_as_the_saved_one():
    products = common.load_products()
    rows = [0, 7, 500]
    for model in common.available_models():
        if model in ("sbert", "sbertnet"):
            continue                                   # would download the model
        fresh = recommend.load_encoder(model).encode(products["text"].iloc[rows].tolist())
        saved = common.load_vectors(model)[rows]
        same = np.asarray(fresh.multiply(saved).sum(1)).ravel() if sp.issparse(saved) else (fresh * saved).sum(1)
        assert np.allclose(same, 1, atol=2e-3), model


@pytest.mark.skipif(not (common.ART_DIR / "groups.csv").exists(), reason="needs trained models")
def test_cart_suggests_new_products_for_every_item():
    engine = recommend.Recommender()
    cart = [int(engine.products["id"].iat[i]) for i in (3, 5000, 12000)]
    table = engine.for_cart(cart, 6)
    assert len(table) == 6 and table["id"].is_unique and not set(table["id"]) & set(cart)
    assert table["because_of"].nunique() == 3
    assert len(engine.for_cart([], 6)) == 0


@pytest.mark.skipif(not (common.ART_DIR / "groups.csv").exists(), reason="needs trained models")
def test_a_model_agrees_only_with_its_own_top_100():
    engine = recommend.Recommender()
    source = int(engine.products["id"].iat[3])
    picks = engine.similar_to(source, 12)["id"].tolist()
    votes = engine.who_agrees(source, picks + [source])
    assert votes[-1] == []                                   # a product never votes for itself
    for product, vote in zip(picks, votes):
        for m in engine.models:
            scores = engine._model_scores(m, 3)[0]
            better = (scores > scores[engine.row_of(product)]).sum()
            assert (m in vote) == (better < recommend.TOP and scores[engine.row_of(product)] > 0)
