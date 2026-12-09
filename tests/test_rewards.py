import json

from aulvero.rewards import ifeval_feasible, ifeval_reward, last_number, math_reward


def gt(**kw):
    base = {
        "func_name": None,
        "N": None,
        "quantifier": None,
        "end_phrase": None,
        "keyword_list": None,
        "word": None,
        "forbidden_words": None,
        "letter": None,
        "i": None,
        "first_word": None,
        "postscript_marker": None,
        "options": None,
        "section_splitter": None,
        "original_prompt": None,
    }
    base.update(kw)
    return json.dumps(base)


def test_ifeval_basic_constraints():
    assert ifeval_reward("all lower case here", gt(func_name="validate_lowercase")) == 1.0
    assert ifeval_reward("Not lower", gt(func_name="validate_lowercase")) == 0.0
    assert ifeval_reward("no commas here", gt(func_name="validate_no_commas")) == 1.0
    assert ifeval_reward("a, b", gt(func_name="validate_no_commas")) == 0.0
    assert (
        ifeval_reward(
            "Done. Is there anything else I can help with?",
            gt(func_name="validate_end", end_phrase="Is there anything else I can help with?"),
        )
        == 1.0
    )
    assert ifeval_reward('{"a": 1}', gt(func_name="validate_json_format")) == 1.0
    assert ifeval_reward('```json\n{"a": 1}\n```', gt(func_name="validate_json_format")) == 1.0
    assert ifeval_reward("<<My Title>>\nText", gt(func_name="validate_title")) == 1.0
    assert ifeval_reward("* one\n* two\n* three", gt(func_name="verify_bullet_points", N=3)) == 1.0
    assert (
        ifeval_reward("one two three", gt(func_name="validate_word_constraint", N=5, quantifier="at most"))
        == 1.0
    )
    assert ifeval_reward("Hi.\nP.S. bye", gt(func_name="verify_postscript", postscript_marker="P.S.")) == 1.0
    assert ifeval_reward("x", gt(func_name="unknown")) == 0.0


def test_ifeval_feasible_filters_large_counts():
    assert ifeval_feasible(gt(func_name="verify_bullet_points", N=3))
    assert not ifeval_feasible(gt(func_name="verify_bullet_points", N=16))
    assert not ifeval_feasible(gt(func_name="verify_letter_frequency", N=2, letter="a"))


def test_math_reward():
    assert last_number("so the total is 1,234.") == "1234"
    assert math_reward("Step 1... #### 42", "42") == 1.0
    assert math_reward("The answer is 7", "#### 7") == 1.0
    assert math_reward("I think 8", "7") == 0.0
    assert math_reward("no number", "7") == 0.0
