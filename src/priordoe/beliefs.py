"""From sentences about a field to numbers.

The parameters are rho_row (correlation of neighbours within a row, that is from column to
column), rho_col (within a column) and nugget (share of the plot variance that neighbours do
not share). The correlation of two plots that are h plots apart is (1 - nugget) rho^h.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NUMBER = r"(\d+(?:\.\d+)?)"
WORDS = {
    "not at all": 0.02, "hardly": 0.1, "barely": 0.1, "slightly": 0.25, "a little": 0.25, "somewhat": 0.4,
    "moderately": 0.5, "fairly": 0.6, "quite": 0.65, "strongly": 0.8, "very": 0.85, "extremely": 0.93,
    "almost completely": 0.95, "nearly identical": 0.95,
}  # fmt: skip
FRACTIONS = {"half": 0.5, "a third": 1 / 3, "one third": 1 / 3, "a quarter": 0.25, "two thirds": 2 / 3,
             "three quarters": 0.75, "a tenth": 0.1, "a fifth": 0.2}  # fmt: skip


@dataclass(frozen=True)
class Belief:
    """A central value and an 80 % range for one parameter."""

    parameter: str
    centre: float
    low: float
    high: float
    source: str = ""


class NotUnderstood(ValueError):
    """The sentence does not match any known pattern."""


HINT = (
    "Try sentences like:\n"
    "  neighbouring plots in a row are 80% alike, between 60% and 90%\n"
    "  plots 5 apart in a column are half as alike as direct neighbours\n"
    "  in a row the likeness is gone after 8 plots\n"
    "  about 30% of the variation is pure noise, 20% to 45%"
)


DIGITS = dict(two="2", three="3", four="4", five="5", six="6", seven="7", eight="8", nine="9", ten="10")  # fmt: skip
SMALL = r"(?:(?:the|a|each|one|same|neighbouring|adjacent)\s+)*"
IN_ROW = (
    rf"\b(?:in|along|within)\s+{SMALL}rows?\b|\b(?:across|between)\s+{SMALL}(?:columns?|ranges?)\b"
)
IN_COL = (
    rf"\b(?:in|along|within)\s+{SMALL}(?:columns?|ranges?)\b|\b(?:across|between)\s+{SMALL}rows?\b"
)


def _direction(text: str) -> list[str]:
    # "along a row" and "across columns" are the same direction
    row, col = re.search(IN_ROW, text), re.search(IN_COL, text)
    if not row and not col:
        row = re.search(r"\b(?:row|rows|across|side by side|left to right)\b", text)
        col = re.search(r"\b(?:column|columns|range|ranges|along|end to end|up and down)\b", text)
    if row and not col:
        return ["rho_row"]
    if col and not row:
        return ["rho_col"]
    return ["rho_row", "rho_col"]


def _clean(sentence: str) -> str:
    s = re.sub(r"\s+", " ", sentence.lower().strip())
    for word, digit in DIGITS.items():
        s = re.sub(rf"\b{word}\b(?= (?:plots? |rows? |columns? )?(?:apart|away|plots?))", digit, s)
    # "range" next to a number is a range of numbers; elsewhere it is a column of plots
    s = re.sub(r"\brange\b(?=[^a-z]*(?:(?:of|from|is|between|about)[^a-z]+)*\d)", " ", s)
    return re.sub(r"(?<=%)\s*range\b|(?<=percent)\s*range\b", " ", s)


def _percent(text: str) -> list[float]:
    values = [float(x) / 100 for x in re.findall(NUMBER + r"\s*(?:%|percent)", text)]
    # "20 to 45%": the first number has no sign of its own
    m = re.search(NUMBER + r"\s*(?:to|-|–|and)\s*" + NUMBER + r"\s*(?:%|percent)", text)
    if m and float(m[1]) / 100 not in values:
        values.insert(len(values) - 1, float(m[1]) / 100)
    # "a correlation of 0.8"
    return values or [float(x) for x in re.findall(r"(?<![\d.])0?\.\d+\b", text)]


def _refuse_vague(s: str, sentence: str, numbers: int) -> None:
    """Sentences that would be read as the opposite, or as more than they say."""
    if re.search(r"\bnot\b(?! at all)|n't\b|\bnever\b", s):
        raise NotUnderstood(f"please say it without 'not': {sentence!r}\n{HINT}")
    limit = r"\b(?:at least|at most|more than|less than|over|under|above|below|up to)\b"
    if numbers == 1 and re.search(limit + r"[^a-z]*\d", s):
        raise NotUnderstood(f"give the most likely value and a range: {sentence!r}\n{HINT}")


def _range(values: list[float], centre: float, spread: float) -> tuple[float, float, float]:
    """Centre and range from one, two or three numbers; `spread` if no range is given."""
    if len(values) >= 3:
        low, high = sorted(values[1:3])
        centre = values[0]
    elif len(values) == 2:
        low, high = sorted(values)
        centre = (low + high) / 2
    else:
        low, high = centre - spread * centre, centre + spread * (1 - centre)
    if not 0 < low <= centre <= high < 1:
        raise NotUnderstood(
            f"the numbers must satisfy 0 < low <= centre <= high < 1, got {low}, {centre}, {high}"
        )
    return centre, low, high


def parse(sentence: str) -> list[Belief]:
    """Beliefs expressed by one sentence. Raises NotUnderstood with examples.

    Ranges are read as 80 % ranges: the truth lies outside in one case of five. Without a
    range a wide one is assumed. This is pattern matching, not language understanding, so
    check the result with `describe`.
    """
    s = _clean(sentence)
    p = _percent(s)

    if re.search(r"\b(?:noise|measurement error|nugget|unexplained|random error)\b", s):
        if not p:
            for word, x in FRACTIONS.items():
                if word in s:
                    p = [x]
                    break
        if not p:
            raise NotUnderstood(f"no share found in: {sentence!r}\n{HINT}")
        c, lo, hi = _range(p, p[0], 0.5)
        return [Belief("nugget", c, lo, hi, sentence)]

    _refuse_vague(s, sentence, len(p))
    where = _direction(s)
    gone = re.search(
        r"(?:gone|vanish\w*|disappear\w*|fad\w+(?: out)?|no longer alike) (?:after|beyond) (?:about |around )?(\d+)",
        s,
    )
    if gone:
        h = int(gone[1])
        if h < 1:
            raise NotUnderstood("the distance must be at least one plot")
        # "gone" is read as 5 % left; a third nearer or half as far again is plausible
        f = [0.05 ** (1 / x) for x in (h, h / 1.5, h * 1.5)]
        return [Belief(w, f[0], f[1], f[2], sentence) for w in where]

    apart = re.search(r"(\d+) (?:plots? |rows? |columns? )?(?:apart|away)", s)
    if apart:
        h = int(apart[1])
        share = next((x for word, x in FRACTIONS.items() if word in s), p[0] if p else None)
        if share is None or h < 2:
            raise NotUnderstood(
                f"say how alike plots at least 2 apart are, compared with neighbours\n{HINT}"
            )
        if re.search(r"\bas alike as\b|\bof (?:the likeness|neighbours|direct)", s):
            f = [share ** (1 / (h - 1) * k) for k in (1, 1.6, 0.6)]  # rho^h / rho = share
        else:
            f = [share ** (1 / h * k) for k in (1, 1.6, 0.6)]
        return [Belief(w, f[0], f[1], f[2], sentence) for w in where]

    if re.search(r"\b(?:alike|similar|correlated|correlation|same)\b", s):
        if p:
            c, lo, hi = _range(p, p[0], 0.35)
            return [Belief(w, c, lo, hi, sentence) for w in where]
        for word, x in sorted(WORDS.items(), key=lambda kv: -len(kv[0])):
            if word in s:
                c, lo, hi = _range([x], x, 0.35)
                return [Belief(w, c, lo, hi, sentence) for w in where]
    raise NotUnderstood(f"could not read: {sentence!r}\n{HINT}")
