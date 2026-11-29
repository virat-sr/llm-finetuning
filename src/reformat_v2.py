"""
Convert v1 processed data to the v2 format (no need to rerun Stage 1).

v1: user = "Category: X\\nTicket: ...", assistant = reply
v2: user = "Ticket: ...",               assistant = "Category: X\\n\\nreply"

The same train/val/test splits are kept, so v1 and v2 are evaluated on the
same test tickets.

Input:  data/processed/{train,val,test}.jsonl
Output: data/processed_v2/{train,val,test}.jsonl

Run (from the project root):  python3 -I src/reformat_v2.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formatting import CATEGORIES, to_messages  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "data" / "processed_v2"


def convert_row(row):
    messages = json.loads(row["messages"])
    user = next(m["content"] for m in messages if m["role"] == "user")
    reply = next(m["content"] for m in messages if m["role"] == "assistant")
    ticket = user.split("Ticket: ", 1)[1] if "Ticket: " in user else user
    category = row["category"]
    assert category in CATEGORIES, f"Unknown category {category!r}"
    return {"messages": json.dumps(to_messages(category, ticket, reply)), "category": category}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        src = IN_DIR / f"{split}.jsonl"
        dst = OUT_DIR / f"{split}.jsonl"
        counts = Counter()
        with open(src) as fin, open(dst, "w") as fout:
            for line in fin:
                out = convert_row(json.loads(line))
                counts[out["category"]] += 1
                fout.write(json.dumps(out) + "\n")
        print(f"{split}: {sum(counts.values())} rows → {dst.relative_to(ROOT)}")
        print(f"   {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
