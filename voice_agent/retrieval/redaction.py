"""Redaction applied to knowledge *before* it reaches the model.

The source documents are never modified: rules run when chunks are loaded and when
pinned facts are rendered into the system instruction, so turning a rule off reverts
it instantly. The default rule removes price figures, so a public-facing assistant
cannot quote a number that a sales specialist should confirm.

Filtering the model's *input* is more reliable than asking it not to say something:
a figure the model never sees is a figure it cannot repeat.
"""

import re

PRICE_VALUE = re.compile(
    r"(\$|usd|eur|mxn)\s?\d[\d,]*(\.\d+)?(\s?(usd|eur|mxn|dollars?|euros?)\b)?"
    r"|\b\d[\d,]{2,}(\.\d+)?\s?(usd|eur|mxn|dollars?|euros?)\b",
    re.IGNORECASE,
)
PRICE_FIELD = re.compile(
    r"(\b(?:price|cost|msrp|fee|rate)(?:\s+[a-z]+){0,2})\s*[:=|]\s*\d[\d,.]*",
    re.IGNORECASE,
)
ISOLATED_AMOUNT_LINE = re.compile(r"^[ \t]*\d{1,3}(,\d{3})+(\.\d+)?[ \t]*$", re.MULTILINE)
PLACEHOLDER = "a price (ask a specialist)"


def redact_prices(text: str) -> str:
    text = PRICE_FIELD.sub(lambda m: f"{m.group(1)}: {PLACEHOLDER}", text)
    text = PRICE_VALUE.sub(PLACEHOLDER, text)
    return ISOLATED_AMOUNT_LINE.sub(PLACEHOLDER, text)
