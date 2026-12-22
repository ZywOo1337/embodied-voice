"""Conservative public-label parsing for a manually confirmed speech reply.

No likelihood, private task label or acoustic confidence is inferred here.
Parsing proposes an option; the human must still confirm it before posterior
updates use the existing exact-label protocol.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable


_NUMERALS = {"1": "一", "2": "二", "3": "三", "4": "四", "5": "五",
             "6": "六", "7": "七", "8": "八", "9": "九"}
_UNCERTAIN = re.compile(r"不|没|别|否|改|换|或者|还是|也许|可能|大概|好像|确定|随便|都行|不知道|猜")


def _normalize(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split()).strip("，,。.!！?？、;；:：")


def parse_registered_answer(text: str, labels: Iterable[str]) -> str | None:
    """Return one exactly registered label, or None for ambiguous/other text.

    Number aliases are limited to complete phrases, such as '选项一', '第一个'
    and '1'. Negation, alternatives and revisions are deliberately unhandled.
    Exact semantic labels are accepted only when the complete text equals one
    registered label. This function never selects a merely similar word.
    """
    if not isinstance(text, str) or len(text) > 2000:
        return None
    normalized = _normalize(text)
    if not normalized or _UNCERTAIN.search(normalized):
        return None
    matches = set()
    for label in labels:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Registered reply labels must be nonempty strings")
        aliases = {_normalize(label)}
        numbered = re.fullmatch(r"选项([1-9])", _normalize(label))
        if numbered:
            digit = numbered.group(1)
            for number in (digit, _NUMERALS[digit]):
                aliases.update({number, f"选项{number}", f"第{number}个", f"第{number}项",
                                f"第{number}个选项", f"第{number}项选项", f"{number}号",
                                f"选{number}", f"选择{number}", f"我选{number}",
                                f"我选选项{number}", f"我选择选项{number}",
                                f"我选第{number}个", f"选择第{number}个"})
        if normalized in aliases:
            matches.add(label)
    return next(iter(matches)) if len(matches) == 1 else None
