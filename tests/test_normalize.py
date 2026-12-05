from voiceguard.normalize import for_lexicon, for_numbers, redact, spoken_digits_to_numerals


def test_spoken_digits_collapse():
    assert spoken_digits_to_numerals("my number is four five six seven") == "my number is 4567"


def test_double_and_triple():
    assert spoken_digits_to_numerals("two double five triple nine") == "255999"


def test_short_runs_and_words_left_alone():
    assert spoken_digits_to_numerals("one moment please") == "one moment please"
    assert spoken_digits_to_numerals("oh okay two things") == "oh okay two things"


def test_fillers_inside_a_spoken_number_do_not_break_it():
    assert "123456" in for_numbers("it is one two three uh four like five six")


def test_leetspeak_and_spaced_letters():
    assert "jail" in for_lexicon("we will send you to j@il")
    assert "police" in for_lexicon("the p o l i c e will come")
    assert "police" in for_lexicon("the p0lice will come")


def test_contractions_expand():
    assert for_lexicon("I won't, you can't, don't") == "i will not you can not do not"


def test_amounts_survive_leet_folding():
    assert "45000" in for_lexicon("₹45000 is due")


def test_redaction_removes_identifiers_keeps_amounts():
    t = redact("Aadhaar 2345 6789 0123, card 4111-1111-1111-1111, PAN ABCPE1234F, "
               "mail a.b@x.com, amount ₹45,000")
    for leak in ("2345", "6789", "4111", "ABCPE1234F", "a.b@x.com"):
        assert leak not in t
    assert "₹45,000" in t


def test_redaction_catches_spoken_numbers():
    t = redact("your aadhaar is two three four five six seven eight nine zero one two three")
    assert "[NUMBER]" in t and "234567890123" not in t
