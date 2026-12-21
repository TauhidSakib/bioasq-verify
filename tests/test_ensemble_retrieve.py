from src.ensemble import borda_factoid, medoid, vote_list, vote_yesno
from src.retrieve import bm25_rank, top_k


def test_vote_yesno_majority_and_tie():
    assert vote_yesno(["yes", "no", "no"]) == "no"
    assert vote_yesno(["yes", "no"]) == "yes"      # tie -> first model
    assert vote_yesno([None, "maybe"]) is None


def test_borda():
    assert borda_factoid([["A", "B"], ["B", "A"], ["B"]])[0] == "B"


def test_vote_list_majority():
    assert vote_list([["x", "y"], ["x"], ["z"]]) == ["x"]


def test_medoid_picks_central():
    texts = ["the drug inhibits kinase activity", "the drug inhibits kinase activity strongly", "bananas are yellow"]
    assert medoid(texts) in (0, 1)


def test_bm25_ranks_relevant_first():
    docs = ["bananas are yellow fruit", "imatinib inhibits bcr abl kinase", "weather today"]
    assert bm25_rank("what does imatinib inhibit", docs)[0] == 1
    assert top_k("imatinib", docs, 1) == ["imatinib inhibits bcr abl kinase"]
    assert len(top_k("x", docs, None)) == 3
