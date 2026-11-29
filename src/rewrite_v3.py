"""
v3 data: rewrite the dataset's padded reference replies into concise, direct ones.

Why: v2 learned the training replies' style exactly (ROUGE-L 0.365 vs 0.240), but those
replies are padded (median 89 words, stock openers, "Your satisfaction is important to us",
"reach out to our customer support team"), so an LLM judge preferred the prompted
baseline's shorter replies. Cleaning the training targets fixes the style at the source.

The rewriter (qwen2.5:7b by default) must be a different model from the eval judges
(llama3.1:8b, gemma2:9b), so the judges aren't grading their own writing style.

Input:  data/processed_v2/{split}.jsonl  (messages + category)
Output: data/processed_v3/{split}.jsonl  (same format, cleaned reply, plus
        "original_reply" for DPO's verbose-vs-clean pairs and "rewrite_status")

Run locally against Ollama (pilot):
    python3 -I src/rewrite_v3.py --splits test --limit 20
On Kaggle the notebook calls it with --in-dir/--out-dir and more workers.
"""

import argparse
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formatting import to_messages  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

REWRITE_SYSTEM = """You edit customer support replies. Rewrite the reply so it is concise, direct and specific.

Rules:
- Keep every concrete action, step and piece of information from the original.
- Keep every placeholder token exactly as written, e.g. {{Order Number}}, {{Website URL}}. Never invent new placeholders.
- Do not add facts, policies, links, timelines, promises or next steps that are not in the original (e.g. no "we'll send a return label" unless the original says so). If the original only asks the customer for details, the rewrite only asks for those details.
- Remove filler: stock openers ("Absolutely!", "I'm on it!", "Thank you for reaching out", "I'm conscious that..."), long restatements of the ticket, "Your satisfaction is important to us", "every step of the way", "feel free to reach out", generic sign-offs.
- You ARE customer support: never just refer the customer to "our support team". Say what you will do, or what the customer should do. A support phone number or hours from the original may stay as an extra option.
- Open with one short sentence that addresses the customer's issue.
- Keep numbered steps only if the original has steps.
- Aim for 40-80 words: cut the padding, not the substance. Longer only if the original lists steps.
- Output only the rewritten reply. No preamble, no quotes, no category line."""

REWRITE_USER = "Ticket: {ticket}\nCategory: {category}\n\nOriginal reply:\n{reply}"

PLACEHOLDER = re.compile(r"\{\{[^}]+\}\}")
# The dataset's standard placeholders (each in 100+ training replies): using one the
# original didn't have is fine, e.g. asking for the {{Order Number}}.
STANDARD_PLACEHOLDERS = {
    "{{Order Number}}", "{{Customer Support Phone Number}}", "{{Website URL}}",
    "{{Customer Support Hours}}", "{{Account Type}}", "{{Account Category}}", "{{Invoice Number}}",
    "{{Tracking Number}}", "{{Online Company Portal Info}}", "{{Online Order Interaction}}",
    "{{Settings}}", "{{Refund Amount}}", "{{Profile}}", "{{Date Range}}", "{{Account Change}}",
    "{{Upgrade Account}}", "{{Login Page URL}}", "{{Currency Symbol}}", "{{Store Location}}",
    "{{Person Name}}", "{{Forgot Password}}", "{{Delivery City}}", "{{Delivery Country}}",
    "{{Order Status}}", "{{Customer Support Email}}", "{{Profile Type}}",
}
# Contact-support placeholders may be dropped along with the deflection they belong to.
# Greeting / name placeholders only appear in restated-ticket filler ("your bill from
# {{Salutation}} {{Client Last Name}}"), and malformed ones like {{<LOCATION>}} are noise.
DROPPABLE = re.compile(r"\{\{(<[^}]*>|Salutation|Client (First |Last )?Name|Person Name)\}\}")
SUPPORT_CONTACT = {"{{Customer Support Phone Number}}", "{{Customer Support Hours}}",
                   "{{Customer Support Email}}", "{{Live Chat Support}}"}
PREAMBLE = re.compile(r"^[^\n]{0,60}\b(rewritten|revised|concise|edited)( version of the)? (reply|response|version)[^\n]*:\s*", re.I)


def chat(url, model, messages, temperature, timeout=180):
    req = urllib.request.Request(
        url,
        data=json.dumps({"model": model, "messages": messages, "temperature": temperature,
                         "max_tokens": 400}).encode(),
        headers={"Content-Type": "application/json"},
    )
    out = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    return out["choices"][0]["message"]["content"]


def clean_output(text):
    text = PREAMBLE.sub("", text.strip()).strip().strip('"').strip()
    text = re.sub(r"^Category:\s*\w+\s*\n+", "", text).strip()
    # qwen often shortens the dataset's support placeholders; restore the canonical names
    return re.sub(r"\{\{(Phone Number|Support Phone Number)\}\}", "{{Customer Support Phone Number}}", text)


def problems(original, rewritten, ticket=""):
    """Reasons to reject a rewrite (empty list = accept)."""
    issues = []
    if not rewritten:
        issues.append("empty")
        return issues
    kept, orig = set(PLACEHOLDER.findall(rewritten)), set(PLACEHOLDER.findall(original))
    # Placeholders that only echo the ticket (e.g. "from {{Salutation}} {{Client Last Name}}")
    # or belong to a dropped "contact support" line may go; anything else must stay.
    missing = {p for p in orig - kept - set(PLACEHOLDER.findall(ticket)) - SUPPORT_CONTACT
               if not DROPPABLE.fullmatch(p)}
    if missing:
        issues.append(f"lost placeholders {sorted(missing)}")
    invented = kept - orig - STANDARD_PLACEHOLDERS
    if invented:
        issues.append(f"invented placeholders {sorted(invented)}")
    if len(rewritten.split()) > max(len(original.split()), 40):
        issues.append("longer than original")
    last_sentence = re.split(r"(?<=[.!?])\s+", rewritten.strip())[-1]
    if re.search(r"(?i)(reach out to|contact) (our |the )?(customer )?(support|service) team", last_sentence):
        issues.append("ends by deflecting to support")
    return issues


def rewrite(row, url, model):
    """Return (row_out, status). Falls back to the original reply if two attempts fail."""
    messages = json.loads(row["messages"])
    ticket = next(m["content"] for m in messages if m["role"] == "user").split("Ticket: ", 1)[-1]
    answer = next(m["content"] for m in messages if m["role"] == "assistant")
    category = row["category"]
    original = answer.split("\n\n", 1)[1] if answer.startswith("Category:") and "\n\n" in answer else answer

    status, reply = "fallback", original
    prompt = [{"role": "system", "content": REWRITE_SYSTEM},
              {"role": "user", "content": REWRITE_USER.format(ticket=ticket, category=category, reply=original)}]
    for attempt, temp in enumerate((0.2, 0.6)):
        try:
            candidate = clean_output(chat(url, model, prompt, temp))
        except Exception as e:  # network / timeout: retry once, then fall back
            status = f"fallback: error {type(e).__name__}"
            continue
        issues = problems(original, candidate, ticket)
        if not issues:
            status, reply = ("ok" if attempt == 0 else "ok_retry"), candidate
            break
        status = "fallback: " + "; ".join(issues)
        # Second attempt: show the model what was wrong with its first try
        prompt = prompt[:2] + [{"role": "assistant", "content": candidate},
                               {"role": "user", "content": "Fix these problems (lost placeholders must appear verbatim in the reply) and output only the reply: "
                                                           + "; ".join(issues)}]

    out = {"messages": json.dumps(to_messages(category, ticket, reply)), "category": category,
           "original_reply": original, "rewrite_status": status}
    return out


def run_split(in_path, out_path, urls, model, workers, limit=None):
    rows = [json.loads(line) for line in open(in_path)]
    if limit:
        rows = rows[:limit]
    partial = out_path.with_suffix(".partial.jsonl")
    done = {}
    if partial.exists():  # resume after a timeout / restart
        for line in open(partial):
            rec = json.loads(line)
            done[rec["idx"]] = rec["row"]
    todo = [i for i in range(len(rows)) if i not in done]
    print(f"{in_path.name}: {len(rows)} rows, {len(done)} already done, {len(todo)} to go", flush=True)

    start, n = time.time(), 0
    with open(partial, "a") as fpart, ThreadPoolExecutor(workers) as pool:
        for i, out in zip(todo, pool.map(lambda i: rewrite(rows[i], urls[i % len(urls)], model), todo)):
            done[i] = out
            fpart.write(json.dumps({"idx": i, "row": out}) + "\n")
            n += 1
            if n % 200 == 0 or n == len(todo):
                fpart.flush()
                rate = n / (time.time() - start)
                eta = (len(todo) - n) / rate / 60 if rate else 0
                print(f"  {n}/{len(todo)}  {rate:.1f} rows/s  ETA {eta:.0f} min", flush=True)

    with open(out_path, "w") as fout:
        for i in range(len(rows)):
            fout.write(json.dumps(done[i]) + "\n")
    statuses = [done[i]["rewrite_status"].split(":")[0] for i in range(len(rows))]
    words = sorted(len(json.loads(done[i]["messages"])[-1]["content"].split()) for i in range(len(rows)))
    print(f"  → {out_path}  ok={statuses.count('ok')} ok_retry={statuses.count('ok_retry')} "
          f"fallback={statuses.count('fallback')}  median words {words[len(words)//2]}", flush=True)
    partial.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default=str(ROOT / "data" / "processed_v2"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "processed_v3"))
    ap.add_argument("--splits", default="test,train,val")
    ap.add_argument("--url", default="http://localhost:11434/v1/chat/completions",
                    help="comma list: rows are spread across servers (e.g. one Ollama per GPU)")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="pilot: only the first N rows per split")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits.split(","):
        run_split(Path(args.in_dir) / f"{split}.jsonl", out_dir / f"{split}.jsonl",
                  args.url.split(","), args.model, args.workers, args.limit)


if __name__ == "__main__":
    main()
