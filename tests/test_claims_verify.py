from src.claims import join_claims, split_claims, split_sentences
from src.verify import match_quote, normalise


def test_split_keeps_abbreviations_and_decimals():
    s = "Drugs, e.g. imatinib, act on BCR-ABL. The dose was 2.5 mg in Smith et al. 2010. It works."
    assert split_sentences(s) == ["Drugs, e.g. imatinib, act on BCR-ABL.",
                                  "The dose was 2.5 mg in Smith et al. 2010.", "It works."]


def test_split_claims_drops_bare_decision_and_prefix():
    assert split_claims("Yes. Amantadine improves recovery of consciousness.") == [
        "Amantadine improves recovery of consciousness."]
    assert split_claims("No, imatinib is not an antidepressant.") == ["Imatinib is not an antidepressant."]


def test_split_claims_empty():
    assert split_claims("") == [] and split_claims("   ") == []


def test_join_claims():
    assert join_claims(["A b c.", "D e f"]) == "A b c. D e f."


def test_normalise():
    assert normalise("  The  BCR-ABL, kinase! ") == "the bcr abl kinase"


def test_match_exact_after_normalisation():
    m = match_quote("bcr-abl Tyrosine kinase", ["Imatinib inhibits the BCR-ABL tyrosine kinase."])
    assert m["found"] and m["exact"] and m["snippet_idx"] == 0


def test_match_fuzzy_small_typo():
    m = match_quote("inhibits the BCR ABL tyrosine kinas activity", ["Imatinib inhibits the BCR-ABL tyrosine kinase activity in CML."])
    assert m["found"] and not m["exact"] and m["score"] >= 90


def test_match_rejects_paraphrase_and_short():
    assert not match_quote("blocks the abl enzyme strongly in leukaemia", ["Imatinib inhibits the BCR-ABL tyrosine kinase."])["found"]
    assert not match_quote("kinase", ["Imatinib inhibits the BCR-ABL tyrosine kinase."])["found"]


def test_abstain_vote_and_curve():
    from src.abstain import coverage_curve, vote
    assert vote("yesno", ["yes", "yes", "no", "yes"])[:2] == ("yes", 3)
    assert vote("factoid", [["IL-6", "x"], ["il 6"], ["TNF"], ["IL6"]])[:2] == ("il 6", 2)
    curve = coverage_curve([{"agreement": 4, "correct": 1}, {"agreement": 2, "correct": 0}])
    assert curve[0]["coverage"] == 1.0 and curve[2]["coverage"] == 0.5 and curve[2]["selective_accuracy"] == 1.0


def test_agreement_metrics():
    from src.judge_agreement import agreement
    a = agreement([True, True, False, False], [True, True, False, False])
    assert a["accuracy"] == 1.0 and a["kappa"] == 1.0 and a["unsup_recall"] == 1.0
    b = agreement([True, False, True, False], [True, True, False, False])
    assert b["accuracy"] == 0.5 and abs(b["kappa"]) < 1e-9
