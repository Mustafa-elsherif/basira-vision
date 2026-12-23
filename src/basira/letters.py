"""The 28 letters, and which of them differ only by dots or a small mark."""

from __future__ import annotations

LETTERS = tuple(
    [
        "ا",
        "ب",
        "ت",
        "ث",
        "ج",
        "ح",
        "خ",
        "د",
        "ذ",
        "ر",
        "ز",
        "س",
        "ش",
        "ص",
        "ض",
        "ط",
        "ظ",
        "ع",
        "غ",
        "ف",
        "ق",
        "ك",
        "ل",
        "م",
        "ن",
        "ه",
        "و",
        "ي",
    ]
)
NAMES = tuple(
    [
        "ألف",
        "باء",
        "تاء",
        "ثاء",
        "جيم",
        "حاء",
        "خاء",
        "دال",
        "ذال",
        "راء",
        "زاي",
        "سين",
        "شين",
        "صاد",
        "ضاد",
        "طاء",
        "ظاء",
        "عين",
        "غين",
        "فاء",
        "قاف",
        "كاف",
        "لام",
        "ميم",
        "نون",
        "هاء",
        "واو",
        "ياء",
    ]
)
DOTS = dict(zip(LETTERS, map(int, "0123101010103010101120001002"), strict=True))

# Letters in one family share a body shape when written alone.
FAMILIES = ("بتث", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق")


def same_family(a: str, b: str) -> bool:
    return a != b and any(a in family and b in family for family in FAMILIES)
