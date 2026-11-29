# %% [markdown]
# # Stage 3: Preference Alignment (DPO)
#
# **What this does:** Takes the SFT model from Stage 2 and teaches it to prefer
# high-quality responses (specific, actionable) over low-quality ones (vague, unhelpful).
#
# **Runs on:** Kaggle Notebook with T4 GPU (free)
#
# **Time:** ~30-60 minutes
#
# ## Setup Instructions (Kaggle)
# 1. Same as Stage 2 — GPU T4, secrets for WANDB_API_KEY and HF_TOKEN
# 2. Attach the same dataset as Stage 2 (`data/processed_v3/` for v3)

# %% [markdown]
# ## Step 0: Install Dependencies

# %%
!pip install -q unsloth trl peft bitsandbytes wandb datasets

# %% [markdown]
# ## Step 1: Login

# %%
import os
import wandb
from huggingface_hub import login
from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
wandb.login(key=secrets.get_secret("WANDB_API_KEY"))
login(token=secrets.get_secret("HF_TOKEN"))
print("✅ Logged in to W&B and HuggingFace")

# %% [markdown]
# ## Step 2: Load the SFT Model from Stage 2
#
# **What's happening:**
# - Loading the model we fine-tuned in Stage 2 from HuggingFace Hub
# - This is our starting point — DPO will improve it further

# %%
from unsloth import FastLanguageModel
import torch

VERSION = "v3"
SFT_MODEL = f"hadeis/customer-support-qwen25-3b-sft-{VERSION}"
MAX_SEQ_LENGTH = 1024

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=SFT_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
    dtype=None,
)

print(f"✅ Loaded SFT model: {SFT_MODEL}")
print(f"   VRAM used: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

# %% [markdown]
# ## Step 3: Attach LoRA Adapters for DPO
#
# **What's happening:**
# - Adding fresh LoRA adapters on top of the SFT model
# - DPO will only train these new adapters
# - The SFT weights stay frozen as the "reference model"

# %%
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    use_gradient_checkpointing="unsloth",
)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"✅ LoRA attached for DPO")
print(f"   Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

# %% [markdown]
# ## Step 4: Create Preference Pairs
#
# **What's happening:**
# DPO needs pairs of (chosen, rejected) responses for the same ticket.
#
# - **Chosen** = the dataset answer: correct `Category:` line + the human-written reply
# - **Rejected**, three kinds. All keep the `Category:` line so the
#   model learns from the *difference*, not from format:
#   1. **Wrong category + same reply.** This teaches the classification boundary,
#      mostly with confusable categories (ACCOUNT↔SUBSCRIPTION, ORDER↔DELIVERY,
#      REFUND↔INVOICE, ...), which is where the prompted baseline makes mistakes.
#   2. **Right category + degraded reply** (specifics removed, vague filler added)
#   3. **Right category + the original padded reply** (v3). The chosen reply is the
#      cleaned rewrite of the same text, so the only difference is filler, stock
#      openers and "contact our support team" deflections. v2 was judged worse than the
#      prompted baseline for exactly these.
#
# v1 lesson: 40% of v1's rejected answers were a two-sentence generic reply.
# The model separated them instantly (reward accuracy 1.0) and mostly learned
# "longer is better", not better classification or replies.

# %%
import glob
import json
import random
import re
from datasets import load_dataset, Dataset

# ── Shared v2 prompt format (copy of src/formatting.py — keep in sync) ──
CATEGORIES = ("ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK", "INVOICE",
              "ORDER", "PAYMENT", "REFUND", "SHIPPING", "SUBSCRIPTION")

def parse_category(text):
    """First non-empty line must be `Category: <one of CATEGORIES>`."""
    for line in (text or "").splitlines():
        if line.strip():
            m = re.match(r"^[\s*_#>-]*category[\s*_]*:[\s*_]*([A-Za-z]+)", line, re.I)
            return m.group(1).upper() if m and m.group(1).upper() in CATEGORIES else "INVALID"
    return "INVALID"

def find_data(filename):
    """Find the VERSION data file under /kaggle/input (v3 rows carry "original_reply")."""
    for path in glob.glob(f"/kaggle/input/**/{filename}", recursive=True):
        with open(path) as f:
            row = json.loads(f.readline())
        if not json.loads(row["messages"])[1]["content"].startswith("Ticket:"):
            continue
        if ("original_reply" in row) == (VERSION == "v3"):
            return path
    raise FileNotFoundError(f"No {VERSION} {filename} under /kaggle/input — attach data/processed_{VERSION}/")

TRAIN_PATH = find_data("train.jsonl")
VAL_PATH = find_data("val.jsonl")
raw_dataset = load_dataset("json", data_files=TRAIN_PATH, split="train")
SYSTEM_PROMPT = json.loads(raw_dataset[0]["messages"])[0]["content"]  # same prompt as SFT

# ── Rejected type 1: wrong category ──
CONFUSABLE = {
    "ACCOUNT": ["SUBSCRIPTION", "CONTACT"],
    "SUBSCRIPTION": ["ACCOUNT", "CANCEL"],
    "CANCEL": ["SUBSCRIPTION", "ORDER"],
    "ORDER": ["DELIVERY", "CANCEL", "SHIPPING"],
    "DELIVERY": ["ORDER", "SHIPPING"],
    "SHIPPING": ["DELIVERY", "ORDER"],
    "REFUND": ["INVOICE", "PAYMENT"],
    "INVOICE": ["REFUND", "PAYMENT"],
    "PAYMENT": ["INVOICE", "REFUND"],
    "FEEDBACK": ["CONTACT", "REFUND"],
    "CONTACT": ["FEEDBACK", "ACCOUNT"],
}

def wrong_category(category, rng):
    """70% a confusable neighbour, 30% any other category."""
    if rng.random() < 0.7:
        return rng.choice(CONFUSABLE[category])
    return rng.choice([c for c in CATEGORIES if c != category])

# ── Rejected type 2: degraded reply ──
VAGUE_STARTERS = [
    "I understand your concern. ",
    "Thank you for reaching out to us. ",
    "I'm sorry to hear about this issue. ",
    "We appreciate your patience. ",
]

VAGUE_ENDINGS = [
    " Please contact our support team for further assistance.",
    " Our team will look into this matter.",
    " We apologize for any inconvenience caused.",
    " Please try again later or reach out to our help center.",
    " Someone from our team will get back to you shortly.",
]

def degrade_reply(reply, rng):
    """Make the reply vaguer without making it trivially short."""
    if rng.random() < 0.5:
        # Keep the first half of the sentences, then pass the buck
        sentences = re.split(r"(?<=[.!?])\s+", reply)
        kept = " ".join(sentences[: max(1, len(sentences) // 2)])
        return kept + rng.choice(VAGUE_ENDINGS)
    # Remove specifics and actionable references, add filler
    degraded = re.sub(r"#\w+", "", reply)                                 # reference numbers
    degraded = re.sub(r"\d+-\d+ business days", "some time", degraded)    # vague timeline
    degraded = re.sub(r"\$[\d,.]+", "the amount", degraded)               # specific amounts
    degraded = re.sub(r"\{\{[^}]+\}\}", "the relevant page", degraded)    # concrete pointers
    return rng.choice(VAGUE_STARTERS) + degraded + rng.choice(VAGUE_ENDINGS)


# ── Build preference pairs ──

print("🔧 Creating preference pairs...")

NUM_PAIRS = 5000
rng = random.Random(42)
indices = list(range(len(raw_dataset)))
rng.shuffle(indices)
indices = indices[:NUM_PAIRS]

dpo_data = {"prompt": [], "chosen": [], "rejected": []}
kinds = {"wrong_category": 0, "degraded_reply": 0, "padded_original": 0}

for idx in indices:
    example = raw_dataset[idx]
    messages = json.loads(example["messages"])
    category = example["category"]
    answer = messages[2]["content"]                      # "Category: X\n\n<reply>"
    reply = answer.split("\n\n", 1)[1] if "\n\n" in answer else answer

    original = example.get("original_reply") or ""
    has_padded = (VERSION == "v3" and example.get("rewrite_status", "").startswith("ok")
                  and original.strip() != reply.strip())
    r = rng.random()
    if has_padded and r < 0.4:
        rejected_text = f"Category: {category}\n\n{original}"
        kinds["padded_original"] += 1
    elif r < 0.75:
        rejected_text = f"Category: {wrong_category(category, rng)}\n\n{reply}"
        kinds["wrong_category"] += 1
    else:
        rejected_text = f"Category: {category}\n\n{degrade_reply(reply, rng)}"
        kinds["degraded_reply"] += 1

    dpo_data["prompt"].append([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": messages[1]["content"]},   # "Ticket: ..."
    ])
    dpo_data["chosen"].append([{"role": "assistant", "content": answer}])
    dpo_data["rejected"].append([{"role": "assistant", "content": rejected_text}])

print(f"   Pair types: {kinds}")

dpo_dataset = Dataset.from_dict(dpo_data)

# Split into train/val for DPO
dpo_split = dpo_dataset.train_test_split(test_size=0.1, seed=42)
dpo_train = dpo_split["train"]
dpo_val = dpo_split["test"]

print(f"✅ Created {len(dpo_dataset)} preference pairs")
print(f"   DPO Train: {len(dpo_train)}")
print(f"   DPO Val:   {len(dpo_val)}")

# Show one example
print(f"\n📌 Example preference pair:")
print(f"   Prompt: {dpo_train[0]['prompt'][1]['content'][:80]}...")
print(f"   Chosen: {dpo_train[0]['chosen'][0]['content'][:80]}...")
print(f"   Rejected: {dpo_train[0]['rejected'][0]['content'][:80]}...")

# %% [markdown]
# ## Step 5: Configure DPO Training
#
# **Key difference from SFT:**
# - `beta=0.1` controls how far the model can drift from the SFT model.
#   Lower beta = stronger preference learning (model changes more).
#   Higher beta = stays closer to SFT (safer but less improvement).
#   0.1 is the standard starting point.
# - Learning rate is LOWER than SFT (5e-5 vs 2e-4) to prevent
#   "catastrophic forgetting" — losing what SFT taught.
# - Only 1 epoch — DPO converges fast, more epochs = overfitting.

# %%
from trl import DPOConfig, DPOTrainer

HF_USERNAME = "hadeis"
HUB_MODEL_ID = f"{HF_USERNAME}/customer-support-qwen25-3b-dpo-{VERSION}"  # earlier repos stay untouched
RUN_NAME = f"dpo-qwen25-3b-customer-support-{VERSION}"

training_args = DPOConfig(
    output_dir="./dpo-output",
    run_name=RUN_NAME,

    # ── DPO specific ──
    beta=0.1,                        # preference strength (0.1 = standard)

    # ── Training duration ──
    num_train_epochs=1,              # 1 epoch is enough for DPO

    # ── Batch size ──
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,   # effective batch = 8

    # ── Learning rate (lower than SFT to prevent forgetting) ──
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    optim="adamw_8bit",

    # ── Sequence length ──
    max_length=1024,
    max_prompt_length=512,

    # ── Logging ──
    logging_steps=10,
    report_to="wandb",

    # ── Evaluation ──
    eval_strategy="steps",
    eval_steps=100,

    # ── Saving ──
    save_strategy="steps",
    save_steps=100,
    save_total_limit=2,

    # ── Training ──
    bf16=False,
    fp16=True,
    seed=42,

    # ── Hub ──
    push_to_hub=True,
    hub_model_id=HUB_MODEL_ID,
    hub_strategy="checkpoint",
)

print(f"✅ DPO config ready")
print(f"   Beta: {training_args.beta}")
print(f"   Learning rate: {training_args.learning_rate} (lower than SFT's 2e-4)")
print(f"   Epochs: {training_args.num_train_epochs}")
print(f"   Model will be saved to: {HUB_MODEL_ID}")

# %% [markdown]
# ## Step 6: Train with DPO!
#
# **What to watch on W&B:**
# - `rewards/chosen` — should go UP (model scores chosen responses higher)
# - `rewards/rejected` — should go DOWN (model scores rejected responses lower)
# - `rewards/margins` — should go UP (gap between chosen and rejected widens)
# - `rewards/accuracies` — should rise toward ~0.9+. With v2's harder pairs it
#   should NOT be 1.0 from the first steps (that was v1's too-easy-pairs symptom)
# - `loss` — should decrease

# %%
trainer = DPOTrainer(
    model=model,
    args=training_args,
    train_dataset=dpo_train,
    eval_dataset=dpo_val,
    processing_class=tokenizer,
)

print(f"🚀 Starting DPO training...")
trainer.train()
print("✅ DPO training complete!")

# %% [markdown]
# ## Step 7: Save the DPO-Aligned Model

# %%
# Save locally
model.save_pretrained_merged("./dpo-merged", tokenizer, save_method="merged_16bit")
print("✅ Saved merged DPO model locally")

# Push to HuggingFace Hub
model.push_to_hub_merged(
    HUB_MODEL_ID,
    tokenizer,
    save_method="merged_16bit",
    private=False,
)
print(f"✅ Pushed to HuggingFace Hub: {HUB_MODEL_ID}")

# %% [markdown]
# ## Step 8: Compare SFT vs DPO — Sanity Check
#
# Test both models on the same tickets to see the difference.

# %%
FastLanguageModel.for_inference(model)

test_tickets = [
    "I was charged twice for order #12345",
    "I want a refund for the damaged product I received",
    "My subscription renewed but I wanted to cancel",
    "The delivery is 5 days late and nobody is responding",
    "I need to update the billing address on my account",
]

print("🧪 DPO Model Responses:\n")

for ticket in test_tickets:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Ticket: {ticket}"},
    ]

    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")

    output = model.generate(
        input_ids=input_ids,
        max_new_tokens=256,
        temperature=0.7,
        do_sample=True,
    )

    response = tokenizer.decode(output[0][input_ids.shape[-1]:], skip_special_tokens=True)
    print(f"📩 Ticket: {ticket}")
    print(f"🤖 Response: {response}")
    print("-" * 60)

# %% [markdown]
# ## Step 8b: Classification Accuracy on Validation Tickets
#
# Same check as Stage 2: DPO should keep or improve the SFT accuracy.

# %%
from collections import Counter

val_dataset = load_dataset("json", data_files=VAL_PATH, split="train")
val_rng = random.Random(42)
val_sample = val_rng.sample(range(len(val_dataset)), 200)
correct, invalid, confusions = 0, 0, Counter()

for i in val_sample:
    ex = val_dataset[i]
    msgs = json.loads(ex["messages"])[:2]  # system + user (no answer)
    input_ids = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to("cuda")
    out = model.generate(input_ids=input_ids, max_new_tokens=8, do_sample=False)
    pred = parse_category(tokenizer.decode(out[0][input_ids.shape[-1]:], skip_special_tokens=True))
    correct += pred == ex["category"]
    invalid += pred == "INVALID"
    if pred != ex["category"]:
        confusions[(ex["category"], pred)] += 1

val_accuracy = correct / len(val_sample)
print(f"🎯 Val classification accuracy: {val_accuracy:.1%}  (invalid format: {invalid})")
print(f"   Most common mistakes (expected → predicted): {confusions.most_common(5)}")

# %% [markdown]
# ## Step 9: Log Final Metrics

# %%
import json

metrics = {
    "stage": "DPO",
    "sft_model": SFT_MODEL,
    "dpo_model": HUB_MODEL_ID,
    "beta": training_args.beta,
    "learning_rate": training_args.learning_rate,
    "num_preference_pairs": len(dpo_train),
    "pair_types": kinds,
    "val_classification_accuracy": round(val_accuracy, 4),
    "epochs": training_args.num_train_epochs,
    "wandb_url": wandb.run.get_url() if wandb.run else "N/A",
}

print("\n📊 DPO Training Summary:")
print(json.dumps(metrics, indent=2))

with open("dpo_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

wandb.finish()
print("\n✅ Stage 3 complete! DPO-aligned model saved to HuggingFace Hub.")
print("   Next: Stage 4 — Quantization (Kaggle, notebooks/04_quantization_kaggle.py)")
