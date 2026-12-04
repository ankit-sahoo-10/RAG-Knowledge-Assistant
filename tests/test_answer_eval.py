from eval.answer_eval import contains_answer


def test_rewording_is_accepted():
    assert contains_answer("The daily travel allowance is 55 EUR [1].", "a daily allowance of 55 EUR")
    assert contains_answer("It uses port 8575 [1].", "8575")
    assert contains_answer("Pages go to #oncall-data-infrastructure [1].", "#oncall-data-infrastructure")


def test_wrong_number_or_identifier_is_rejected():
    assert not contains_answer("The daily travel allowance is 45 EUR [1].", "a daily allowance of 55 EUR")
    assert not contains_answer("It went down in INC-2001.", "INC-2010")
    assert not contains_answer("I could not find an answer.", "us-central1")


def test_trailing_punctuation_is_ignored():
    assert contains_answer("Shared Alerts was launched in Q3 2023. [1]", "Q3 2023")
    assert contains_answer("It exposes its HTTP API on port 8313.", "8313")
