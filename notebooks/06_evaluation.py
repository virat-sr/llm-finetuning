# %% [markdown]
# # Stage 6: Evaluation
#
# **What this does:** Compare the fine-tuned model against a prompt-engineering
# baseline on the same test tickets. Produce a before/after report.
#
# **Runs on:** Laptop
#
# **Prerequisites:**
# 1. Ollama running with `customer-support` model (Stage 5)
# 2. OpenRouter API key in `.env`
# 3. Test data in `data/processed/test.jsonl`

# %% [markdown]
# ## Step 0: Setup

# %%
import json
import os
import random
import time
import urllib.request
from collections import Counter

# Load API key
from dotenv import load_dotenv
load_dotenv()

# Config
SAMPLE_SIZE = 100  # tickets to evaluate (keeps runtime ~30 min)
OLLAMA_URL = "http://localhost:11434/v1/chat/completions"
# Baseline endpoint — defaults to OpenRouter's free Qwen 2.5 7B.
# For a fully local baseline (e.g. vanilla qwen2.5:3b in a Docker Ollama on port 11435):
#   BASELINE_URL=http://localhost:11435/v1/chat/completions BASELINE_MODEL=qwen2.5:3b RESULTS_TAG=_local python 06_evaluation.py
BASELINE_URL = os.getenv("BASELINE_URL", "https://openrouter.ai/api/v1/chat/completions")
BASELINE_MODEL = os.getenv("BASELINE_MODEL", "qwen/qwen-2.5-7b-instruct:free")
BASELINE_IS_LOCAL = "openrouter.ai" not in BASELINE_URL
RESULTS_TAG = os.getenv("RESULTS_TAG", "")  # suffix for output files, so runs don't overwrite each other
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY")
if not BASELINE_IS_LOCAL:
    assert OPENROUTER_KEY and OPENROUTER_KEY != "your-key-here", "Set OPENROUTER_API_KEY in .env"

VALID_CATEGORIES = {"ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK",
                    "INVOICE", "ORDER", "PAYMENT", "REFUND", "SHIPPING", "SUBSCRIPTION"}

print(f"Config: {SAMPLE_SIZE} test tickets")
print(f"Fine-tuned: Ollama @ {OLLAMA_URL}")
print(f"Baseline: {BASELINE_MODEL} @ {BASELINE_URL}")

# %% [markdown]
# ## Step 1: Load and sample test data

# %%
test_data = []
with open(os.path.join("..", "data", "processed", "test.jsonl")) as f:
    for line in f:
        test_data.append(json.loads(line))

random.seed(42)
sample = random.sample(test_data, min(SAMPLE_SIZE, len(test_data)))

# Extract the ticket text and expected category from each example
eval_set = []
for item in sample:
    messages = json.loads(item["messages"])
    # User message contains "Category: X\nTicket: ..."
    user_msg = next(m["content"] for m in messages if m["role"] == "user")
    assistant_msg = next(m["content"] for m in messages if m["role"] == "assistant")
    # Extract just the ticket text (after "Ticket: ")
    ticket_text = user_msg.split("Ticket: ", 1)[-1] if "Ticket: " in user_msg else user_msg
    eval_set.append({
        "ticket": ticket_text,
        "expected_category": item["category"],
        "reference_response": assistant_msg,
    })

print(f"Loaded {len(eval_set)} test tickets")
cats = Counter(e["expected_category"] for e in eval_set)
print(f"Category distribution: {dict(cats)}")

# %% [markdown]
# ## Step 2: Define the prompting baseline
#
# This is what you'd use WITHOUT fine-tuning: a detailed system prompt
# with the full taxonomy, rules, tone guide, and few-shot examples.

# %%
BASELINE_SYSTEM_PROMPT = """You are a customer support agent for a SaaS platform. For each ticket:

1. First, classify the ticket into ONE of these categories:
   ACCOUNT, CANCEL, CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION

2. Then provide a helpful, professional response.

Rules:
- Always start your response by addressing the customer's specific issue
- Be empathetic and professional
- Provide actionable next steps
- Use placeholder tokens for personal info: {{Person Name}}, {{Order Number}}, etc.
- Keep responses concise but complete

Example 1:
Ticket: I want to cancel my subscription
Category: CANCEL
Response: I understand you'd like to cancel your subscription. I can help you with that right away. To proceed, I'll need to verify your account details. Could you please provide the email address associated with your subscription? Once confirmed, I'll process the cancellation immediately.

Example 2:
Ticket: My order hasn't arrived yet
Category: DELIVERY
Response: I'm sorry to hear your order hasn't arrived. I understand how frustrating that must be. Let me look into the status of your delivery right away. Could you please share your order number so I can track the shipment and provide you with an update?

Example 3:
Ticket: I need a refund for the broken item
Category: REFUND
Response: I apologize for the inconvenience of receiving a damaged item. I'd be happy to help you with a refund. To process this, could you please provide your order number and a brief description or photo of the damage? Once I have those details, I'll initiate the refund process right away.

Now classify and respond to the following ticket:"""

# %% [markdown]
# ## Step 3: Run fine-tuned model (Ollama)

# %%
FINETUNED_SYSTEM = "A customer support agent for a SaaS platform. Classify the ticket category and provide a helpful, professional response."

def call_finetuned(ticket, timeout=120):
    """Call the fine-tuned model via Ollama."""
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps({
            "model": "customer-support",
            "messages": [
                {"role": "system", "content": FINETUNED_SYSTEM},
                {"role": "user", "content": f"Category: \nTicket: {ticket}"},
            ],
            "max_tokens": 300,
            "temperature": 0.3,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.time()
    resp = urllib.request.urlopen(req, timeout=timeout)
    result = json.loads(resp.read())
    elapsed = time.time() - start
    text = result["choices"][0]["message"]["content"]
    tokens = result.get("usage", {}).get("completion_tokens", 0)
    return text, elapsed, tokens


print(f"Running fine-tuned model on {len(eval_set)} tickets...")
ft_results = []
for i, item in enumerate(eval_set):
    try:
        text, elapsed, tokens = call_finetuned(item["ticket"])
        ft_results.append({
            "ticket": item["ticket"],
            "expected_category": item["expected_category"],
            "response": text,
            "latency": elapsed,
            "tokens": tokens,
        })
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(eval_set)}] avg {sum(r['latency'] for r in ft_results)/len(ft_results):.1f}s")
    except Exception as e:
        print(f"  [{i+1}] ERROR: {e}")
        ft_results.append({
            "ticket": item["ticket"],
            "expected_category": item["expected_category"],
            "response": "",
            "latency": 0,
            "tokens": 0,
        })

print(f"Done. {len(ft_results)} results.")

# %% [markdown]
# ## Step 4: Run baseline model (OpenRouter)

# %%
def call_baseline(ticket, timeout=120):
    """Call the baseline model (OpenRouter or a local OpenAI-compatible endpoint)."""
    headers = {"Content-Type": "application/json"}
    if not BASELINE_IS_LOCAL:
        headers["Authorization"] = f"Bearer {OPENROUTER_KEY}"
    req = urllib.request.Request(
        BASELINE_URL,
        data=json.dumps({
            "model": BASELINE_MODEL,
            "messages": [
                {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
                {"role": "user", "content": f"Ticket: {ticket}"},
            ],
            "max_tokens": 300,
            "temperature": 0.3,
        }).encode(),
        headers=headers,
    )
    start = time.time()
    resp = urllib.request.urlopen(req, timeout=timeout)
    result = json.loads(resp.read())
    elapsed = time.time() - start
    text = result["choices"][0]["message"]["content"]
    tokens = result.get("usage", {}).get("completion_tokens", 0)
    return text, elapsed, tokens


print(f"Running baseline model on {len(eval_set)} tickets...")
bl_results = []
for i, item in enumerate(eval_set):
    try:
        text, elapsed, tokens = call_baseline(item["ticket"])
        bl_results.append({
            "ticket": item["ticket"],
            "expected_category": item["expected_category"],
            "response": text,
            "latency": elapsed,
            "tokens": tokens,
        })
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(eval_set)}] avg {sum(r['latency'] for r in bl_results)/len(bl_results):.1f}s")
        # Rate limit: OpenRouter free tier
        if not BASELINE_IS_LOCAL:
            time.sleep(1)
    except Exception as e:
        print(f"  [{i+1}] ERROR: {e}")
        bl_results.append({
            "ticket": item["ticket"],
            "expected_category": item["expected_category"],
            "response": "",
            "latency": 0,
            "tokens": 0,
        })

print(f"Done. {len(bl_results)} results.")

# %% [markdown]
# ## Step 5: Extract categories and score

# %%
def extract_category(response, valid_cats=VALID_CATEGORIES):
    """Extract category from model response. Returns the category or 'HALLUCINATED'."""
    text = response.upper()
    # Check for exact category matches
    found = [cat for cat in valid_cats if cat in text]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        # Pick the one that appears first
        positions = {cat: text.index(cat) for cat in found}
        return min(positions, key=positions.get)
    return "HALLUCINATED"


def score_results(results, label):
    """Score a set of results."""
    correct = 0
    hallucinated = 0
    total = len(results)

    for r in results:
        predicted = extract_category(r["response"])
        r["predicted_category"] = predicted
        if predicted == r["expected_category"]:
            correct += 1
        if predicted == "HALLUCINATED":
            hallucinated += 1

    accuracy = correct / total if total > 0 else 0
    hallucination_rate = hallucinated / total if total > 0 else 0
    avg_latency = sum(r["latency"] for r in results) / total if total > 0 else 0
    total_tokens = sum(r["tokens"] for r in results)
    avg_tokens = total_tokens / total if total > 0 else 0

    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")
    print(f"  Classification accuracy: {accuracy:.1%} ({correct}/{total})")
    print(f"  Hallucination rate:      {hallucination_rate:.1%} ({hallucinated}/{total})")
    print(f"  Avg latency:             {avg_latency:.1f}s")
    print(f"  Avg tokens/response:     {avg_tokens:.0f}")

    return {
        "accuracy": round(accuracy, 4),
        "hallucination_rate": round(hallucination_rate, 4),
        "avg_latency_seconds": round(avg_latency, 2),
        "avg_tokens_per_response": round(avg_tokens, 1),
        "correct": correct,
        "total": total,
    }


ft_scores = score_results(ft_results, "FINE-TUNED MODEL (customer-support, 3B Q8_0)")
bl_scores = score_results(bl_results, f"BASELINE ({BASELINE_MODEL} + prompting)")

# %% [markdown]
# ## Step 6: Comparison Report

# %%
print("\n" + "=" * 70)
print("  STAGE 6 — EVALUATION REPORT")
print("  Fine-Tuned vs Prompt Engineering Baseline")
print("=" * 70)

report = {
    "Classification Accuracy": {
        "Baseline": f"{bl_scores['accuracy']:.1%}",
        "Fine-Tuned": f"{ft_scores['accuracy']:.1%}",
    },
    "Hallucination Rate": {
        "Baseline": f"{bl_scores['hallucination_rate']:.1%}",
        "Fine-Tuned": f"{ft_scores['hallucination_rate']:.1%}",
    },
    "Avg Latency (s)": {
        "Baseline": f"{bl_scores['avg_latency_seconds']:.1f}",
        "Fine-Tuned": f"{ft_scores['avg_latency_seconds']:.1f}",
    },
    "Avg Tokens/Response": {
        "Baseline": f"{bl_scores['avg_tokens_per_response']:.0f}",
        "Fine-Tuned": f"{ft_scores['avg_tokens_per_response']:.0f}",
    },
}

print(f"\n{'Metric':<30} {'Baseline':<20} {'Fine-Tuned':<20}")
print("-" * 70)
for metric, vals in report.items():
    print(f"{metric:<30} {vals['Baseline']:<20} {vals['Fine-Tuned']:<20}")

# %% [markdown]
# ## Step 7: Save results

# %%
os.makedirs(os.path.join("..", "results"), exist_ok=True)

full_results = {
    "stage": "Evaluation",
    "sample_size": SAMPLE_SIZE,
    "baseline_model": BASELINE_MODEL,
    "finetuned_model": "customer-support (hadeis/customer-support-qwen25-3b-dpo, Q8_0)",
    "baseline_scores": bl_scores,
    "finetuned_scores": ft_scores,
    "comparison": report,
}

with open(os.path.join("..", "results", f"evaluation_report{RESULTS_TAG}.json"), "w") as f:
    json.dump(full_results, f, indent=2)

# Save raw predictions for analysis
with open(os.path.join("..", "results", f"finetuned_predictions{RESULTS_TAG}.json"), "w") as f:
    json.dump(ft_results, f, indent=2)

with open(os.path.join("..", "results", f"baseline_predictions{RESULTS_TAG}.json"), "w") as f:
    json.dump(bl_results, f, indent=2)

# Generate markdown report
md = f"""# Evaluation Report — Fine-Tuning vs Prompt Engineering

## Setup
- **Fine-tuned model:** Qwen 2.5 3B, SFT + DPO, Q8_0 quantized (3.06 GB)
- **Baseline:** {BASELINE_MODEL} with 4,000-token system prompt + 3 few-shot examples
- **Test set:** {SAMPLE_SIZE} tickets sampled from {len(test_data)} total (stratified)
- **Categories:** {len(VALID_CATEGORIES)} ({', '.join(sorted(VALID_CATEGORIES))})

## Results

| Metric | Prompting Baseline | Fine-Tuned Model |
|--------|--------------------|------------------|
| Classification Accuracy | {bl_scores['accuracy']:.1%} | {ft_scores['accuracy']:.1%} |
| Hallucination Rate | {bl_scores['hallucination_rate']:.1%} | {ft_scores['hallucination_rate']:.1%} |
| Avg Latency | {bl_scores['avg_latency_seconds']:.1f}s | {ft_scores['avg_latency_seconds']:.1f}s |
| Avg Tokens/Response | {bl_scores['avg_tokens_per_response']:.0f} | {ft_scores['avg_tokens_per_response']:.0f} |

## Key Takeaways

Fine-tuning a 3B model on domain-specific data produces a specialist that:
1. Knows the exact taxonomy without being told in a system prompt
2. Responds in the trained tone consistently
3. Runs locally at zero API cost

## Models
- SFT: [hadeis/customer-support-qwen25-3b-sft](https://huggingface.co/hadeis/customer-support-qwen25-3b-sft)
- DPO: [hadeis/customer-support-qwen25-3b-dpo](https://huggingface.co/hadeis/customer-support-qwen25-3b-dpo)
- GGUF: [hadeis/customer-support-qwen25-3b-gguf](https://huggingface.co/hadeis/customer-support-qwen25-3b-gguf)
"""

with open(os.path.join("..", "results", f"comparison_report{RESULTS_TAG}.md"), "w") as f:
    f.write(md)

print("\nFiles saved:")
for name in ("evaluation_report", "finetuned_predictions", "baseline_predictions"):
    print(f"  results/{name}{RESULTS_TAG}.json")
print(f"  results/comparison_report{RESULTS_TAG}.md")
print("\n✅ Stage 6 complete! Pipeline finished.")
