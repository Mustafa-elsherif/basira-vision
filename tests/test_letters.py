from basira.letters import DOTS, DOTS_BELOW, FAMILIES, LETTERS, NAMES, same_family


def test_alphabet_is_complete():
    assert len(set(LETTERS)) == len(NAMES) == 28
    assert set(DOTS) == set(LETTERS)


def test_dots_tell_family_members_apart():
    for family in FAMILIES:
        assert len({(DOTS[x], x in DOTS_BELOW) for x in family}) == len(family)


def test_families():
    assert same_family("ب", "ت")
    assert not same_family("ب", "ب")
    assert not same_family("ب", "ج")
