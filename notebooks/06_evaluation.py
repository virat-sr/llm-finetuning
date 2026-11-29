# %% [markdown]
# # Stage 6: Evaluation
#
# **What this does:** Compare the fine-tuned model against a prompt-engineering
# baseline on the same test tickets, on two things:
#   1. **Classification**: strict `Category: X` first line, scored vs the label
#   2. **Reply quality**: ROUGE-L vs the reference reply, plus an optional
#      pairwise LLM judge
#
# **Baseline:** vanilla Qwen2.5-3B-Instruct (`qwen2.5:3b` in Ollama), i.e. the same
# base model *without* fine-tuning, plus a few-shot system prompt. So the
# comparison isolates what fine-tuning adds.
#
# **Runs on:** your laptop (native Ollama or Docker) or Kaggle
# (`notebooks/06_evaluation_kaggle.ipynb` runs this same script on a T4 GPU).
#
# **Prerequisites:**
# 1. Ollama running with `customer-support` and `qwen2.5:3b` (`./setup_mac.sh`)
# 2. Test data: `data/processed_v2/test.jsonl` (`python3 -I src/reformat_v2.py`)
#
# **Settings (env vars, all optional):**
# | Var | Default | |
# |---|---|---|
# | `SAMPLE_SIZE` | 100 | tickets, seed 42, so the same tickets every run |
# | `FINETUNED_URL` / `FINETUNED_MODEL` | localhost:11434 / `customer-support` | |
# | `FINETUNED_FORMAT` | `v2` | `v1` = the old prompt (`Category: \nTicket: ...`) for the v1 model |
# | `BASELINE_URL` / `BASELINE_MODEL` | same server / `qwen2.5:3b` | OpenRouter URLs use `OPENROUTER_API_KEY` |
# | `JUDGE_MODELS` / `JUDGE_URL` | off / same server | comma list, e.g. `llama3.1:8b,gemma2:9b`; each pair is judged in both A/B orders (`JUDGE_MODEL` still works for one judge) |
# | `FINETUNED_SOURCE` | `model` | `reference` = score the test set's reference replies instead of the model (ceiling check for the training data) |
# | `TEST_DATA` | `../data/processed_v2/test.jsonl` | |
# | `RESULTS_DIR` / `RESULTS_TAG` | `../results` / `""` | tag is a file-name suffix |

# %% [markdown]
# ## Step 0: Setup

# %%
import json
import os
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent / "src"))
from formatting import CATEGORIES, INVALID, SYSTEM_PROMPT, parse_category, strip_category  # noqa: E402

from dotenv import load_dotenv
load_dotenv()

SAMPLE_SIZE = int(os.getenv("SAMPLE_SIZE", "100"))
OLLAMA_URL = "http://localhost:11434/v1/chat/completions"
FINETUNED_URL = os.getenv("FINETUNED_URL", OLLAMA_URL)
FINETUNED_MODEL = os.getenv("FINETUNED_MODEL", "customer-support")
FINETUNED_FORMAT = os.getenv("FINETUNED_FORMAT", "v2")
BASELINE_URL = os.getenv("BASELINE_URL", OLLAMA_URL)
BASELINE_MODEL = os.getenv("BASELINE_MODEL", "qwen2.5:3b")
JUDGE_MODELS = [m.strip() for m in os.getenv("JUDGE_MODELS", os.getenv("JUDGE_MODEL", "")).split(",") if m.strip()]
FINETUNED_SOURCE = os.getenv("FINETUNED_SOURCE", "model")
JUDGE_URL = os.getenv("JUDGE_URL", OLLAMA_URL)
TEST_DATA = Path(os.getenv("TEST_DATA", HERE.parent / "data" / "processed_v2" / "test.jsonl"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", HERE.parent / "results"))
RESULTS_TAG = os.getenv("RESULTS_TAG", "")
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY")

assert FINETUNED_FORMAT in ("v1", "v2"), "FINETUNED_FORMAT must be v1 or v2"
assert FINETUNED_SOURCE in ("model", "reference"), "FINETUNED_SOURCE must be model or reference"
if FINETUNED_SOURCE == "reference":
    FINETUNED_MODEL = "reference replies"
if "openrouter.ai" in BASELINE_URL:
    assert OPENROUTER_KEY and OPENROUTER_KEY != "your-key-here", "Set OPENROUTER_API_KEY in .env"

print(f"Config: {SAMPLE_SIZE} test tickets from {TEST_DATA}")
print(f"Fine-tuned: {FINETUNED_MODEL} ({FINETUNED_FORMAT} prompt) @ {FINETUNED_URL}")
print(f"Baseline:   {BASELINE_MODEL} + few-shot prompt @ {BASELINE_URL}")
print(f"Judges:     {', '.join(JUDGE_MODELS) + ' @ ' + JUDGE_URL if JUDGE_MODELS else 'off'}")

# %% [markdown]
# ## Step 1: Load and sample test data

# %%
test_data = [json.loads(line) for line in open(TEST_DATA)]

# Same seed and file order as v1, so every run uses the same tickets
random.seed(42)
sample = random.sample(test_data, min(SAMPLE_SIZE, len(test_data)))

eval_set = []
for item in sample:
    messages = json.loads(item["messages"])
    user_msg = next(m["content"] for m in messages if m["role"] == "user")
    assistant_msg = next(m["content"] for m in messages if m["role"] == "assistant")
    eval_set.append({
        "ticket": user_msg.split("Ticket: ", 1)[-1],
        "expected_category": item["category"],
        "reference_response": strip_category(assistant_msg),  # works for v1 and v2 data
    })

print(f"Loaded {len(eval_set)} test tickets")
print(f"Category distribution: {dict(Counter(e['expected_category'] for e in eval_set))}")

# %% [markdown]
# ## Step 2: Prompts
#
# - **Fine-tuned:** the same short system prompt it was trained with
#   (`src/formatting.py`); the taxonomy and tone are in the weights.
# - **Baseline:** taxonomy, rules and 3 few-shot examples in the system prompt,
#   i.e. what you'd do *without* fine-tuning.

# %%
BASELINE_SYSTEM_PROMPT = """You are a customer support agent for a SaaS platform. For each ticket:

1. First, classify the ticket into ONE of these categories:
   """ + ", ".join(CATEGORIES) + """

2. Then provide a helpful, professional response.

Output format (exactly):
Category: <CATEGORY>

<response>

Rules:
- Always start your response by addressing the customer's specific issue
- Be empathetic and professional
- Provide actionable next steps
- Use placeholder tokens for personal info: {{Person Name}}, {{Order Number}}, etc.
- Keep responses concise but complete

Example 1:
Ticket: I want to cancel my subscription
Category: CANCEL

I understand you'd like to cancel your subscription. I can help you with that right away. To proceed, I'll need to verify your account details. Could you please provide the email address associated with your subscription? Once confirmed, I'll process the cancellation immediately.

Example 2:
Ticket: My order hasn't arrived yet
Category: DELIVERY

I'm sorry to hear your order hasn't arrived. I understand how frustrating that must be. Let me look into the status of your delivery right away. Could you please share your order number so I can track the shipment and provide you with an update?

Example 3:
Ticket: I need a refund for the broken item
Category: REFUND

I apologize for the inconvenience of receiving a damaged item. I'd be happy to help you with a refund. To process this, could you please provide your order number and a brief description or photo of the damage? Once I have those details, I'll initiate the refund process right away.

Now classify and respond to the following ticket:"""

V1_SYSTEM_PROMPT = ("A customer support agent for a SaaS platform. Classify the ticket "
                    "category and provide a helpful, professional response.")

def finetuned_messages(ticket):
    if FINETUNED_FORMAT == "v1":
        return [{"role": "system", "content": V1_SYSTEM_PROMPT},
                {"role": "user", "content": f"Category: \nTicket: {ticket}"}]
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Ticket: {ticket}"}]

def baseline_messages(ticket):
    return [{"role": "system", "content": BASELINE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Ticket: {ticket}"}]

print(f"Prompt size (≈ chars/4 tokens): fine-tuned ~{len(SYSTEM_PROMPT)//4}, "
      f"baseline ~{len(BASELINE_SYSTEM_PROMPT)//4}")

# %% [markdown]
# ## Step 3: Run both models

# %%
def chat(url, model, messages, max_tokens=300, temperature=0.3, timeout=120):
    """Call an OpenAI-compatible chat endpoint. Returns (text, seconds, completion_tokens)."""
    headers = {"Content-Type": "application/json"}
    if "openrouter.ai" in url:
        headers["Authorization"] = f"Bearer {OPENROUTER_KEY}"
    req = urllib.request.Request(
        url,
        data=json.dumps({"model": model, "messages": messages,
                         "max_tokens": max_tokens, "temperature": temperature}).encode(),
        headers=headers,
    )
    start = time.time()
    result = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    elapsed = time.time() - start
    return (result["choices"][0]["message"]["content"], elapsed,
            result.get("usage", {}).get("completion_tokens", 0))


def run_model(label, url, model, build_messages):
    print(f"Running {label} on {len(eval_set)} tickets...")
    results = []
    for i, item in enumerate(eval_set):
        row = {"ticket": item["ticket"], "expected_category": item["expected_category"],
               "response": "", "latency": 0.0, "tokens": 0, "error": None}
        try:
            row["response"], row["latency"], row["tokens"] = chat(url, model, build_messages(item["ticket"]))
        except Exception as e:
            row["error"] = str(e)
            print(f"  [{i+1}] ERROR: {e}")
        results.append(row)
        if (i + 1) % 10 == 0:
            ok = [r for r in results if not r["error"]]
            avg = sum(r["latency"] for r in ok) / max(1, len(ok))
            print(f"  [{i+1}/{len(eval_set)}] avg {avg:.1f}s", flush=True)
        if "openrouter.ai" in url:
            time.sleep(1)  # free-tier rate limit
    return results


def reference_results():
    """Ceiling check: the test set's own reference replies, scored like a model."""
    return [{"ticket": item["ticket"], "expected_category": item["expected_category"],
             "response": f"Category: {item['expected_category']}\n\n{item['reference_response']}",
             "latency": 0.0, "tokens": len(item["reference_response"].split()), "error": None}
            for item in eval_set]


if FINETUNED_SOURCE == "reference":
    ft_results = reference_results()
else:
    ft_results = run_model("fine-tuned", FINETUNED_URL, FINETUNED_MODEL, finetuned_messages)
bl_results = run_model("baseline", BASELINE_URL, BASELINE_MODEL, baseline_messages)

# %% [markdown]
# ## Step 4: Reply quality: ROUGE-L and optional pairwise judge
#
# - **ROUGE-L F1**: longest-common-subsequence word overlap with the reference
#   reply. It's cheap and objective, and rewards matching the trained tone and structure.
# - **Judges** (if `JUDGE_MODELS` is set): each judge sees the ticket and both replies
#   twice, in both A/B orders. A side wins only if the judge picks it both times, which
#   cancels position bias (v2's single-order judge picked reply B 61% of the time).

# %%
def rouge_l(candidate, reference):
    """ROUGE-L F1 on lowercase word tokens."""
    c = re.findall(r"\w+", candidate.lower())
    r = re.findall(r"\w+", reference.lower())
    if not c or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for cw in c:
        cur = [0]
        for j, rw in enumerate(r):
            cur.append(prev[j] + 1 if cw == rw else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(c), lcs / len(r)
    return 2 * p * rec / (p + rec)


for item, ft, bl in zip(eval_set, ft_results, bl_results):
    for row in (ft, bl):
        row["predicted_category"] = parse_category(row["response"])
        row["reply"] = strip_category(row["response"])
        row["rouge_l"] = round(rouge_l(row["reply"], item["reference_response"]), 4)

JUDGE_PROMPT = """You are grading two customer support replies to the same ticket.
Pick the reply that better addresses the customer's actual issue: specific, accurate,
actionable, professional. Ignore length unless it hurts clarity.

Ticket: {ticket}

Reply A:
{a}

Reply B:
{b}

Answer with exactly one letter: A or B."""

def ask_judge(model, ticket, a, b):
    """Return "A", "B" or "" (unparseable / error)."""
    try:
        verdict, _, _ = chat(JUDGE_URL, model,
                             [{"role": "user", "content": JUDGE_PROMPT.format(ticket=ticket, a=a, b=b)}],
                             max_tokens=3, temperature=0)
        return (re.findall(r"\b[AB]\b", verdict.upper()) or [""])[0]
    except Exception as e:
        print(f"  judge ERROR ({model}): {e}")
        return ""


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return (round(centre - half, 4), round(centre + half, 4))


def sign_test_p(k, n):
    """Two-sided exact binomial test against 50%."""
    from math import comb
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


# Each pair is judged twice per judge, once in each A/B order. A side wins only if
# the judge picks it both times; otherwise it's a tie (position bias or no preference).
judges = {}
for jm in JUDGE_MODELS:
    print(f"Judging {len(eval_set)} pairs with {jm} (both orders)...")
    votes = {"finetuned": 0, "baseline": 0, "tie": 0, "error": 0}
    first_pos = 0
    for i, (item, ft, bl) in enumerate(zip(eval_set, ft_results, bl_results)):
        if ft["error"] or bl["error"]:
            votes["error"] += 1
            ft.setdefault("judge", {})[jm] = bl.setdefault("judge", {})[jm] = "error"
            continue
        v1 = ask_judge(jm, item["ticket"], ft["reply"], bl["reply"])  # ft = A
        v2 = ask_judge(jm, item["ticket"], bl["reply"], ft["reply"])  # ft = B
        first_pos += (v1 == "A") + (v2 == "A")
        if v1 == "A" and v2 == "B":
            outcome = "finetuned"
        elif v1 == "B" and v2 == "A":
            outcome = "baseline"
        else:
            outcome = "tie"
        votes[outcome] += 1
        ft.setdefault("judge", {})[jm] = bl.setdefault("judge", {})[jm] = outcome
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(eval_set)}] {votes}", flush=True)
    decisive = votes["finetuned"] + votes["baseline"]
    judged = len(eval_set) - votes["error"]
    judges[jm] = {
        **votes,
        "finetuned_win_rate": round(votes["finetuned"] / decisive, 4) if decisive else 0,
        "win_rate_ci95": wilson(votes["finetuned"], decisive),
        "sign_test_p": sign_test_p(votes["finetuned"], decisive),
        "position_A_rate": round(first_pos / (2 * judged), 4) if judged else 0,
    }
    print(f"Judge {jm}: {judges[jm]}")

# %% [markdown]
# ## Step 5: Score

# %%
def score_results(results, label):
    total = len(results)
    ok = [r for r in results if not r["error"]]
    correct = sum(r["predicted_category"] == r["expected_category"] for r in results)
    invalid = sum(r["predicted_category"] == INVALID for r in ok)
    confusions = Counter((r["expected_category"], r["predicted_category"])
                         for r in ok if r["predicted_category"] != r["expected_category"])
    n_ok = max(1, len(ok))
    scores = {
        "accuracy": round(correct / total, 4) if total else 0,
        "invalid_format_rate": round(invalid / total, 4) if total else 0,
        "errors": total - len(ok),
        "avg_rouge_l": round(sum(r["rouge_l"] for r in ok) / n_ok, 4),
        "avg_latency_seconds": round(sum(r["latency"] for r in ok) / n_ok, 2),
        "avg_tokens_per_response": round(sum(r["tokens"] for r in ok) / n_ok, 1),
        "correct": correct,
        "total": total,
        "top_confusions": [f"{e} → {p} ({n})" for (e, p), n in confusions.most_common(5)],
    }
    print(f"\n{'='*60}\n  {label}\n{'='*60}")
    print(f"  Classification accuracy: {scores['accuracy']:.1%} ({correct}/{total})")
    print(f"  Invalid format rate:     {scores['invalid_format_rate']:.1%} ({invalid}/{total})")
    print(f"  Request errors:          {scores['errors']}")
    print(f"  Reply ROUGE-L (vs ref):  {scores['avg_rouge_l']:.3f}")
    print(f"  Avg latency:             {scores['avg_latency_seconds']:.1f}s")
    print(f"  Avg tokens/response:     {scores['avg_tokens_per_response']:.0f}")
    print(f"  Top confusions:          {scores['top_confusions']}")
    return scores


ft_scores = score_results(ft_results, f"FINE-TUNED ({FINETUNED_MODEL})")
bl_scores = score_results(bl_results, f"BASELINE ({BASELINE_MODEL} + few-shot prompt)")
for jm, j in judges.items():
    decisive = max(1, j["finetuned"] + j["baseline"])
    ft_scores[f"judge_win_rate:{jm}"] = round(j["finetuned"] / decisive, 4)
    bl_scores[f"judge_win_rate:{jm}"] = round(j["baseline"] / decisive, 4)

# %% [markdown]
# ## Step 6: Comparison Report

# %%
rows = [
    ("Classification Accuracy", "accuracy", "{:.1%}"),
    ("Invalid Format Rate", "invalid_format_rate", "{:.1%}"),
    ("Reply ROUGE-L (vs reference)", "avg_rouge_l", "{:.3f}"),
]
for jm in judges:
    rows.append((f"Judge Win Rate ({jm}, decisive pairs)", f"judge_win_rate:{jm}", "{:.1%}"))
rows += [
    ("Avg Latency (s)", "avg_latency_seconds", "{:.1f}"),
    ("Avg Tokens/Response", "avg_tokens_per_response", "{:.0f}"),
]
report = {name: {"Baseline": fmt.format(bl_scores[key]), "Fine-Tuned": fmt.format(ft_scores[key])}
          for name, key, fmt in rows}

print("\n" + "=" * 70)
print("  STAGE 6 — EVALUATION REPORT: Fine-Tuned vs Prompt Engineering Baseline")
print("=" * 70)
print(f"\n{'Metric':<34} {'Baseline':<18} {'Fine-Tuned':<18}")
print("-" * 70)
for metric, vals in report.items():
    print(f"{metric:<34} {vals['Baseline']:<18} {vals['Fine-Tuned']:<18}")

# %% [markdown]
# ## Step 7: Save results

# %%
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
out = lambda name: RESULTS_DIR / f"{name}{RESULTS_TAG}"

full_results = {
    "stage": "Evaluation",
    "sample_size": len(eval_set),
    "test_data": str(TEST_DATA),
    "baseline_model": BASELINE_MODEL,
    "finetuned_model": FINETUNED_MODEL,
    "finetuned_prompt_format": FINETUNED_FORMAT,
    "finetuned_source": FINETUNED_SOURCE,
    "judge_models": JUDGE_MODELS or None,
    "judges": judges or None,
    "baseline_scores": bl_scores,
    "finetuned_scores": ft_scores,
    "comparison": report,
}
json.dump(full_results, open(out("evaluation_report").with_suffix(".json"), "w"), indent=2)
json.dump(ft_results, open(out("finetuned_predictions").with_suffix(".json"), "w"), indent=2)
json.dump(bl_results, open(out("baseline_predictions").with_suffix(".json"), "w"), indent=2)

judge_md = ""
if judges:
    judge_md = "**Judges** (fine-tuned vs baseline, per pair after both orders)\n\n" + \
        "| Judge | FT wins | Baseline wins | Ties | FT win rate (decisive) | 95% CI | p (sign test) | Picks A |\n" + \
        "|---|---|---|---|---|---|---|---|\n" + "\n".join(
            f"| `{m}` | {j['finetuned']} | {j['baseline']} | {j['tie']} | {j['finetuned_win_rate']:.1%} | "
            f"{j['win_rate_ci95'][0]:.0%}–{j['win_rate_ci95'][1]:.0%} | {j['sign_test_p']} | {j['position_A_rate']:.0%} |"
            for m, j in judges.items()) + "\n"
table = "\n".join(f"| {m} | {v['Baseline']} | {v['Fine-Tuned']} |" for m, v in report.items())
md = f"""# Evaluation Report — Fine-Tuning vs Prompt Engineering

## Setup
- **Fine-tuned model:** `{FINETUNED_MODEL}` (Qwen 2.5 3B, SFT + DPO, GGUF), short system prompt (~{len(SYSTEM_PROMPT)//4} tokens)
- **Baseline:** `{BASELINE_MODEL}`, the same 3B base model without fine-tuning, with taxonomy + rules + 3 few-shot examples (~{len(BASELINE_SYSTEM_PROMPT)//4} tokens)
- **Test set:** {len(eval_set)} tickets sampled (seed 42) from {len(test_data)} held-out test tickets
- **Categories:** {len(CATEGORIES)} ({', '.join(CATEGORIES)})
- **Classification scoring:** strict, the first line must be `Category: <one of the {len(CATEGORIES)}>`
- **Reply quality:** ROUGE-L F1 vs the reference reply{f"; pairwise judges {', '.join(f'`{m}`' for m in JUDGE_MODELS)}, each pair judged in both A/B orders (a win needs both orders to agree, otherwise a tie)" if JUDGE_MODELS else ""}

## Results

| Metric | Prompting Baseline | Fine-Tuned Model |
|--------|--------------------|------------------|
{table}

{judge_md}
**Most common mistakes (expected → predicted)**
- Baseline: {', '.join(bl_scores['top_confusions']) or 'none'}
- Fine-tuned: {', '.join(ft_scores['top_confusions']) or 'none'}
"""
open(out("comparison_report").with_suffix(".md"), "w").write(md)

print("\nFiles saved:")
for name, ext in (("evaluation_report", ".json"), ("finetuned_predictions", ".json"),
                  ("baseline_predictions", ".json"), ("comparison_report", ".md")):
    print(f"  {out(name).with_suffix(ext)}")
print("\n✅ Stage 6 complete!")
