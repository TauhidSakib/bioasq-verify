from src.evaluate import (factoid_scores, gold_synsets, list_scores, rouge2, rouge_su4,
                          skip_bigrams, toks, yesno_macro_f1)


def test_rouge_identical_is_one():
    s = "Imatinib inhibits the BCR-ABL tyrosine kinase."
    assert rouge2(s, [s]) == 1.0
    assert rouge_su4(s, [s]) == 1.0


def test_rouge_disjoint_is_zero():
    assert rouge2("alpha beta gamma", ["delta epsilon zeta"]) == 0.0
    assert rouge_su4("alpha beta gamma", ["delta epsilon zeta"]) == 0.0


def test_rouge2_hand_computed():
    # cand bigrams: a b, b c, c d ; ref bigrams: a b, b c, c e -> overlap 2, P=R=2/3
    assert abs(rouge2("a b c d", ["a b c e"]) - 2 / 3) < 1e-9


def test_rouge_takes_max_over_references():
    assert rouge2("a b c", ["x y z", "a b c"]) == 1.0


def test_skip_bigram_gap_limit():
    c = skip_bigrams(toks("a b c d e f g"), max_gap=4)
    assert c[("a", "f")] == 1      # 4 words in between: allowed
    assert c[("a", "g")] == 0      # 5 words in between: not allowed
    assert c[("a",)] == 1          # unigrams included


def test_gold_synsets_both_formats():
    assert gold_synsets(["Development"]) == [{"development"}]
    assert gold_synsets([["TNF", "tumor necrosis factor"], ["IL-6"]]) == [{"tnf", "tumor necrosis factor"}, {"il 6"}]


def test_factoid_rr():
    s = factoid_scores(["foo", "IL-6", "bar"], [["IL6", "il-6"]])
    assert s == {"strict": 0.0, "lenient": 1.0, "rr": 0.5}
    assert factoid_scores([], [["x"]])["rr"] == 0.0


def test_list_f1_counts_each_gold_once():
    s = list_scores(["TNF", "tumor necrosis factor", "IL-6", "junk"], [["TNF", "tumor necrosis factor"], ["IL-6"]])
    assert s["precision"] == 0.5 and s["recall"] == 1.0


def test_yesno_macro_f1():
    assert yesno_macro_f1(["yes", "no"], ["yes", "no"]) == 1.0
    assert yesno_macro_f1(["yes", "yes"], ["yes", "no"]) == (2 / 3 + 0) / 2


def test_bootstrap_ci_contains_mean_and_paired_detects_shift():
    from src.stats import boot_ci, paired_boot
    ci = boot_ci([0, 1] * 50)
    assert ci["lo"] <= 0.5 <= ci["hi"]
    assert paired_boot([1.0] * 30, [0.0] * 30)["significant"]
    assert not paired_boot([0, 1] * 20, [1, 0] * 20)["significant"]


def test_rouge155_identity_and_zero():
    from src.evaluate import rouge155
    same = rouge155("the cat sat on the mat", ["the cat sat on the mat"])
    assert abs(same["r155_2_f"] - 1) < 1e-9 and abs(same["r155_su4_f"] - 1) < 1e-9
    assert rouge155("", ["the cat"])["r155_su4_f"] == 0.0
    two = rouge155("the cat sat on the mat", ["the cat sat on the mat", "dogs bark loudly at night"])
    assert two["r155_2_f"] < 1  # averaged over references (ROUGE-1.5.5 default), not max
