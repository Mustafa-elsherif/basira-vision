"""The 28 letters, and which of them differ only by dots or a small mark."""

from __future__ import annotations

LETTERS = tuple("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
NAMES = tuple(
    "ألف باء تاء ثاء جيم حاء خاء دال ذال راء زاي سين شين صاد ضاد طاء ظاء عين غين فاء قاف "
    "كاف لام ميم نون هاء واو ياء".split()
)
DOTS = {letter: 0 for letter in LETTERS}
DOTS |= dict.fromkeys("بجخذزضظغفن", 1) | dict.fromkeys("تقي", 2) | dict.fromkeys("ثش", 3)
DOTS_BELOW = frozenset("بجي")

# Letters in one family share a body shape when written alone.
FAMILIES = ("بتث", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق")


def same_family(a: str, b: str) -> bool:
    return a != b and any(a in family and b in family for family in FAMILIES)
