"""ICAO 9303 MRZ parsing with 7-3-1 check digits (TD3 passports and TD1 ID cards)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

_W = (7, 3, 1)


def _val(ch: str) -> int:
    if ch.isdigit():
        return int(ch)
    if ch == "<":
        return 0
    if "A" <= ch <= "Z":
        return ord(ch) - 55
    raise ValueError(ch)


def check_digit(data: str) -> int:
    return sum(_val(c) * _W[i % 3] for i, c in enumerate(data)) % 10


def _ok(data: str, digit: str) -> bool:
    if not digit.isdigit():
        # '<' is allowed as filler check digit only when data is all fillers
        return digit == "<" and set(data) <= {"<"}
    try:
        return check_digit(data) == int(digit)
    except ValueError:
        return False


@dataclass
class MRZResult:
    format: str
    fields: dict[str, str] = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)

    @property
    def all_valid(self) -> bool:
        return all(self.checks.values()) if self.checks else False


def _clean(lines: list[str]) -> list[str]:
    return [re.sub(r"\s+", "", l.upper()) for l in lines if l.strip()]


def parse_mrz(lines: list[str]) -> MRZResult | None:
    ls = _clean(lines)
    if len(ls) == 2 and all(len(l) == 44 for l in ls):
        return _td3(ls)
    if len(ls) == 3 and all(len(l) == 30 for l in ls):
        return _td1(ls)
    return None


def _td3(ls: list[str]) -> MRZResult:
    l2 = ls[1]
    r = MRZResult("TD3")
    r.fields = {
        "doc_number": l2[0:9].rstrip("<"),
        "nationality": l2[10:13],
        "dob": l2[13:19],
        "sex": l2[20],
        "expiry": l2[21:27],
        "surname": ls[0][5:].split("<<")[0].replace("<", " ").strip(),
    }
    r.checks = {
        "doc_number": _ok(l2[0:9], l2[9]),
        "dob": _ok(l2[13:19], l2[19]),
        "expiry": _ok(l2[21:27], l2[27]),
        "personal_number": _ok(l2[28:42], l2[42]),
        "composite": _ok(l2[0:10] + l2[13:20] + l2[21:43], l2[43]),
    }
    return r


def _td1(ls: list[str]) -> MRZResult:
    l1, l2 = ls[0], ls[1]
    r = MRZResult("TD1")
    r.fields = {
        "doc_number": l1[5:14].rstrip("<"),
        "dob": l2[0:6],
        "sex": l2[7],
        "expiry": l2[8:14],
        "nationality": l2[15:18],
        "surname": ls[2].split("<<")[0].replace("<", " ").strip(),
    }
    r.checks = {
        "doc_number": _ok(l1[5:14], l1[14]),
        "dob": _ok(l2[0:6], l2[6]),
        "expiry": _ok(l2[8:14], l2[14]),
        "composite": _ok(l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29], l2[29]),
    }
    return r


def parse_yymmdd(s: str, *, future_ok: bool, today: date | None = None) -> date | None:
    """Resolve a 2-digit year: expiry is within [today-10y, today+20y]; DOB is in the past."""
    try:
        yy, mm, dd = int(s[0:2]), int(s[2:4]), int(s[4:6])
    except ValueError:
        return None
    today = today or date.today()
    for century in (2000, 1900):
        try:
            d = date(century + yy, mm, dd)
        except ValueError:
            return None
        if future_ok:
            if today.year - 10 <= d.year <= today.year + 20:
                return d
        elif d <= today:
            return d
    return None
