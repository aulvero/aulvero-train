from aulvero.grounded_eval import abstains, matches, score, score_closed_book, summary

ANS = {"lang": "en", "ds": "squad_v2", "answerable": True, "gold": ["France"]}
UNANS = {"lang": "en", "ds": "squad_v2", "answerable": False, "gold": []}
YES = {"lang": "en", "ds": "hotpotqa", "answerable": True, "gold": ["yes"]}


def test_abstention_strings_of_the_agent():
    assert abstains("The sources don't say.")
    assert abstains("Les sources ne le disent pas.")
    assert abstains("I'm not sure.")
    assert not abstains("Normandy is in France [1].")


def test_answerable():
    assert score(ANS, "Normandy is a region in France [1].") == "correct"
    assert score(ANS, "The sources don't say.") == "over_refusal"
    assert score(ANS, "Normandy is in Belgium [1].") == "wrong"
    assert not matches("Francesca [1].", ["France"])  # whole words only


def test_unanswerable_and_yes_no():
    assert score(UNANS, "The sources don't say.") == "abstained"
    assert score(UNANS, "In 1066 [1].") == "invented"
    assert score(YES, "Yes [1][2].") == "correct"
    assert score(YES, "No [1][2].") == "wrong"


def test_closed_book_and_summary():
    assert score_closed_book({"gold": ["Michio Sugeno"]}, "Michio Sugeno received it.") == "correct"
    assert score_closed_book({"gold": ["Michio Sugeno"]}, "I'm not sure.") == "not_attempted"
    s = summary([ANS, ANS, UNANS, UNANS], ["correct", "over_refusal", "abstained", "invented"])["all"]
    assert s["over_refusal_rate"] == 0.5 and s["invented_rate"] == 0.25
