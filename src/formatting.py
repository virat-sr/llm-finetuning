"""
Shared prompt format (v2) — the single source of truth for how a ticket is
presented to the model and what the model must output.

Used by:
  - src/data_pipeline.py   (builds training data)
  - src/reformat_v2.py     (converts v1 processed data to v2)
  - notebooks/06_evaluation.py (prompts + strict category parsing)

The Kaggle notebooks (02/03/04) can't import from src/, so they carry an
inline copy of SYSTEM_PROMPT / parse_category — keep those in sync.

v1 lesson: the category was put in the *user* message, so the model never
learned to predict it. In v2 the user message is only the ticket and the
assistant must output the category on its first line.
"""

import re

CATEGORIES = (
    "ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK", "INVOICE",
    "ORDER", "PAYMENT", "REFUND", "SHIPPING", "SUBSCRIPTION",
)

SYSTEM_PROMPT = (
    "You are a customer support agent for a SaaS platform. "
    "Classify the ticket into exactly one category: "
    + ", ".join(CATEGORIES)
    + ". Reply in this format:\n"
    "Category: <CATEGORY>\n\n"
    "<a helpful, professional response to the customer>"
)

INVALID = "INVALID"

_CATEGORY_LINE = re.compile(r"^[\s*_#>-]*category[\s*_]*:[\s*_]*([A-Za-z]+)", re.IGNORECASE)


def to_messages(category, ticket, response):
    """Build one v2 training example as a list of chat messages."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Ticket: {ticket}"},
        {"role": "assistant", "content": f"Category: {category}\n\n{response}"},
    ]


def parse_category(text):
    """Strictly parse the category from the first non-empty line.

    Returns one of CATEGORIES, or INVALID if the first line is not
    `Category: <one of CATEGORIES>` (tolerating markdown like **Category:**).
    """
    for line in (text or "").splitlines():
        if line.strip():
            m = _CATEGORY_LINE.match(line)
            if m and m.group(1).upper() in CATEGORIES:
                return m.group(1).upper()
            return INVALID
    return INVALID


def strip_category(text):
    """Return the reply text without the leading `Category:` line."""
    lines = (text or "").splitlines()
    for i, line in enumerate(lines):
        if line.strip():
            if _CATEGORY_LINE.match(line):
                rest = "\n".join(lines[i + 1:]).strip()
                # Some models write "Response: ..." after the category
                return re.sub(r"^\**response\**\s*:\s*", "", rest, flags=re.IGNORECASE)
            break
    return (text or "").strip()
