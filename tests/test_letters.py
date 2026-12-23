from basira.letters import DOTS, FAMILIES, LETTERS, NAMES, same_family


def test_alphabet_is_complete():
    assert len(set(LETTERS)) == len(NAMES) == 28


def test_dots():
    groups = {n: "".join(x for x in LETTERS if DOTS[x] == n) for n in range(4)}
    assert groups[3] == "ثش"
    assert groups[2] == "تقي"
    assert groups[1] == "بجخذزضظغفن"


def test_family_members_have_different_dots():
    for family in FAMILIES:
        assert len({DOTS[x] for x in family}) == len(family)
    assert same_family("ب", "ت")
    assert not same_family("ب", "ب")
    assert not same_family("ب", "ج")
