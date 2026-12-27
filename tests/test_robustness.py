from src.open_judge import MAX_PREMISE_WORDS, premise
from src.robustness import holm, p_two_sided


def test_holm_step_down():
    out = holm({"a": 0.001, "b": 0.03, "c": 0.04})
    assert out["a"]["reject_h0"] and not out["b"]["reject_h0"] and not out["c"]["reject_h0"]
    assert abs(out["a"]["holm_threshold"] - 0.05 / 3) < 1e-12


def test_holm_stops_after_first_failure():
    # 'c' would pass its own threshold (0.05) but Holm stops at the first non-rejection
    out = holm({"a": 0.03, "b": 0.03, "c": 0.04})
    assert not any(v["reject_h0"] for v in out.values())


def test_p_two_sided():
    assert p_two_sided([1, 1, 1], [1, 1, 1]) == 1.0
    assert p_two_sided([1.0] * 50, [0.0] * 50) < 0.01


def test_premise_ranks_and_caps():
    snips = ["cats sleep a lot", "the BRCA1 gene is linked to breast cancer"] + ["filler words here"] * 200
    p = premise("BRCA1 breast cancer", snips)
    assert p.startswith("the BRCA1 gene")
    assert len(p.split()) <= MAX_PREMISE_WORDS + 10
