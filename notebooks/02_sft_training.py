# %% [markdown]
# # Stage 2: Supervised Fine-Tuning (SFT)
#
# **What this does:** Takes the cleaned data from Stage 1 and teaches a base model
# (Qwen 2.5 3B) to classify customer support tickets and draft responses.
#
# **Runs on:** Kaggle Notebook with T4 GPU (free)
#
# **Time:** ~1-2 hours
#
# ## Setup Instructions (Kaggle)
# 1. Create a new Kaggle Notebook
# 2. Settings → Accelerator → GPU T4 x2
# 3. Add Kaggle Secrets:
#    - `WANDB_API_KEY` → from wandb.ai/settings
#    - `HF_TOKEN` → from huggingface.co/settings/tokens (write access)
# 4. Upload `data/processed_v3/train.jsonl` and `val.jsonl` as a Kaggle Dataset (v3; `src/rewrite_v3.py`)
#    (e.g. a new version of `fine-tune-data`) and attach it via Add Data
#
# ## v2 changes (why v1 didn't learn to classify)
# - Data: the model now OUTPUTS `Category: X` on its first line (v1 got the
#   category as input, so it never learned to predict it)
# - Loss only on the assistant reply (`train_on_responses_only`)
# - 1 epoch (the Bitext data is highly templated; 2 epochs mostly memorises)
# - Classification accuracy check on validation tickets after training

# %% [markdown]
# ## Step 0: Install Dependencies

# %%
# Install Unsloth (2x faster training on free T4)
# This cell takes ~3-5 minutes on first run
!pip install -q unsloth trl peft bitsandbytes wandb datasets

# %% [markdown]
# ## Step 1: Login to W&B and HuggingFace

# %%
import os
import wandb
from huggingface_hub import login

# Load secrets (Kaggle stores them securely)
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()

wandb_key = secrets.get_secret("WANDB_API_KEY")
hf_token = secrets.get_secret("HF_TOKEN")

wandb.login(key=wandb_key)
login(token=hf_token)

print("✅ Logged in to W&B and HuggingFace")

# %% [markdown]
# ## Step 2: Load the Base Model
#
# **What's happening:**
# - Loading Qwen 2.5 3B in 4-bit quantized mode (QLoRA)
# - Full model = ~6GB → 4-bit = ~2.5GB → fits easily in T4's 16GB VRAM
# - Unsloth makes this 2x faster than standard loading

# %%
from unsloth import FastLanguageModel
import torch

# ── Config ──
MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct"  # 3B fits comfortably on T4 (16GB)
MAX_SEQ_LENGTH = 1024
LOAD_IN_4BIT = True       # QLoRA — 4-bit quantization

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=LOAD_IN_4BIT,
    dtype=None,  # auto-detect (float16 on T4)
)

print(f"✅ Loaded {MODEL_NAME}")
print(f"   VRAM used: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

# %% [markdown]
# ## Step 3: Attach LoRA Adapters
#
# **What's happening:**
# - Adding small trainable adapter layers to the frozen model
# - Only ~1% of parameters get trained (the LoRA adapters)
# - `r=16` = rank of the adapter (higher = more capacity, more memory)
# - `lora_alpha=16` = scaling factor (rule of thumb: alpha = rank)
# - Targeting all attention + MLP projection layers for best results

# %%
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                    # LoRA rank — 16 is a good default
    lora_alpha=16,           # scaling factor — alpha = rank is the heuristic
    lora_dropout=0.05,       # small dropout to prevent overfitting
    target_modules=[         # which layers get LoRA adapters
        "q_proj", "k_proj", "v_proj", "o_proj",   # attention layers
        "gate_proj", "up_proj", "down_proj",        # MLP layers
    ],
    bias="none",
    use_gradient_checkpointing="unsloth",  # saves VRAM
)

# Count trainable parameters
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"✅ LoRA attached")
print(f"   Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

# %% [markdown]
# ## Step 4: Load Training Data
#
# **What's happening:**
# - Loading the cleaned JSONL from Stage 1
# - Each example is already in chat template format:
#   `{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}`
# - SFTTrainer will tokenize these using the model's chat template

# %%
import glob
import json
from datasets import load_dataset

# ── Shared v2 prompt format (copy of src/formatting.py — keep in sync) ──
CATEGORIES = ("ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK", "INVOICE",
              "ORDER", "PAYMENT", "REFUND", "SHIPPING", "SUBSCRIPTION")
SYSTEM_PROMPT = (
    "You are a customer support agent for a SaaS platform. "
    "Classify the ticket into exactly one category: " + ", ".join(CATEGORIES) +
    ". Reply in this format:\nCategory: <CATEGORY>\n\n"
    "<a helpful, professional response to the customer>"
)

def parse_category(text):
    """First non-empty line must be `Category: <one of CATEGORIES>`."""
    import re
    for line in (text or "").splitlines():
        if line.strip():
            m = re.match(r"^[\s*_#>-]*category[\s*_]*:[\s*_]*([A-Za-z]+)", line, re.I)
            return m.group(1).upper() if m and m.group(1).upper() in CATEGORIES else "INVALID"
    return "INVALID"

# ── Find the data for VERSION in the attached Kaggle dataset(s) ──
# v2+ rows have a user message starting with "Ticket:" (v1 started with "Category:").
# v3 rows also carry "original_reply" (the padded reply before src/rewrite_v3.py cleaned it).
VERSION = "v3"

def find_data(filename):
    for path in glob.glob(f"/kaggle/input/**/{filename}", recursive=True):
        with open(path) as f:
            row = json.loads(f.readline())
        if not json.loads(row["messages"])[1]["content"].startswith("Ticket:"):
            continue
        if ("original_reply" in row) == (VERSION == "v3"):
            return path
    raise FileNotFoundError(f"No {VERSION} {filename} under /kaggle/input — attach the {VERSION} dataset "
                            f"(data/processed_{VERSION}/)")

TRAIN_PATH = find_data("train.jsonl")
VAL_PATH = find_data("val.jsonl")
print(f"Train: {TRAIN_PATH}\nVal:   {VAL_PATH}")

train_dataset = load_dataset("json", data_files=TRAIN_PATH, split="train")
val_dataset = load_dataset("json", data_files=VAL_PATH, split="train")

# Parse messages from JSON string to list
def parse_messages(example):
    example["messages"] = json.loads(example["messages"])
    return example

train_dataset = train_dataset.map(parse_messages)
val_dataset = val_dataset.map(parse_messages)

print(f"✅ Loaded data")
print(f"   Train: {len(train_dataset)} examples")
print(f"   Val:   {len(val_dataset)} examples")
print(f"   Sample roles: {[m['role'] for m in train_dataset[0]['messages']]}")

# %% [markdown]
# ## Step 5: Configure Training
#
# **What each setting does:**
# - `num_train_epochs=1`: One full pass through the training data.
#   The Bitext data is highly templated, so a second pass mostly memorises
#   (v1 used 2 epochs).
# - `learning_rate=2e-4`: How big each weight update step is.
#   Too high = model oscillates and never converges.
#   Too low = model learns too slowly.
#   2e-4 is the standard for LoRA fine-tuning.
# - `per_device_train_batch_size=4`: Process 4 examples at once.
#   Limited by GPU memory.
# - `gradient_accumulation_steps=4`: Accumulate gradients over 4 mini-batches
#   before updating weights. Effective batch size = 4 × 4 = 16.
# - `warmup_ratio=0.03`: Start with tiny learning rate and ramp up over
#   the first 3% of training. Prevents early instability.
# - `lr_scheduler_type="cosine"`: Learning rate decreases following a cosine
#   curve. Smooth decay works better than sudden drops.

# %%
from trl import SFTConfig, SFTTrainer

# ── Unique run name for W&B ──
RUN_NAME = f"sft-qwen25-3b-customer-support-{VERSION}"

# ── HuggingFace Hub repo to save the model ──
# Change this to your HuggingFace username
HF_USERNAME = "hadeis"
HUB_MODEL_ID = f"{HF_USERNAME}/customer-support-qwen25-3b-sft-{VERSION}"  # earlier repos stay untouched

training_args = SFTConfig(
    output_dir="./sft-output",
    run_name=RUN_NAME,

    # ── Training duration ──
    num_train_epochs=1,
    max_steps=-1,                    # -1 = use num_train_epochs

    # ── Batch size (reduced to prevent OOM on T4) ──
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,   # effective batch = 2 × 8 = 16 (same)

    # ── Learning rate ──
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    weight_decay=0.01,
    optim="adamw_8bit",              # 8-bit Adam saves VRAM

    # ── Sequence length (reduced to save VRAM) ──
    max_length=1024,

    # ── Logging ──
    logging_steps=10,                # log to W&B every 10 steps
    report_to="wandb",

    # ── Evaluation ──
    eval_strategy="steps",
    eval_steps=200,                  # evaluate every 200 steps

    # ── Saving ──
    save_strategy="steps",
    save_steps=100,                  # checkpoint every 100 steps (safe against crashes)
    save_total_limit=3,              # keep 3 most recent checkpoints

    # ── Training ──
    bf16=False,                      # T4 doesn't support bf16
    fp16=True,                       # T4 uses fp16
    seed=42,

    # ── Hub ──
    push_to_hub=True,
    hub_model_id=HUB_MODEL_ID,
    hub_strategy="checkpoint",
)

print(f"✅ Training config ready")
print(f"   Epochs: {training_args.num_train_epochs}")
print(f"   Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"   Learning rate: {training_args.learning_rate}")
print(f"   Model will be saved to: {HUB_MODEL_ID}")

# %% [markdown]
# ## Step 6: Train!
#
# **What to watch on the W&B dashboard:**
# - `train/loss` — should decrease over time. If it spikes, something is wrong.
# - `eval/loss` — should follow train/loss down. If it starts going UP while
#   train/loss goes down, the model is overfitting → stop training.
# - `train/learning_rate` — should follow a cosine curve (ramp up then smooth decay).
#
# **Expected timeline on T4:**
# - ~20,966 examples × 1 epoch ÷ 16 effective batch = ~1,310 steps
# - ~1 hour total

# %%
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
)

# ── Train only on the assistant reply ──
# Without this (v1), the loss also covered the system prompt and the ticket,
# which the model never has to generate. Qwen 2.5 chat-template markers:
from unsloth.chat_templates import train_on_responses_only
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)

print(f"📊 Total training steps: {trainer.state.max_steps if hasattr(trainer.state, 'max_steps') else 'calculating...'}")
print(f"🚀 Starting training...")

trainer.train()

print("✅ Training complete!")

# %% [markdown]
# ## Step 7: Save the Final Model
#
# **What's happening:**
# - Merging LoRA adapters back into the base model weights
# - Pushing the full merged model to HuggingFace Hub
# - This creates a standalone model that doesn't need the LoRA setup to run

# %%
# Save locally first
model.save_pretrained_merged("./sft-merged", tokenizer, save_method="merged_16bit")
print("✅ Saved merged model locally")

# Push to HuggingFace Hub
model.push_to_hub_merged(
    HUB_MODEL_ID,
    tokenizer,
    save_method="merged_16bit",
    private=False,
)
print(f"✅ Pushed to HuggingFace Hub: {HUB_MODEL_ID}")

# %% [markdown]
# ## Step 8: Quick Sanity Check
#
# Test the trained model on a few examples to see if it works.

# %%
# Switch model to inference mode
FastLanguageModel.for_inference(model)

test_tickets = [
    "I need to cancel my subscription immediately",
    "I was charged twice for order #12345",
    "How do I update my shipping address?",
    "I want a refund for the damaged product I received",
    "Can I upgrade from the basic plan to premium?",
]

print("🧪 Sanity check — testing on 5 example tickets:\n")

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
# The number that matters for Stage 6. Only the first line (`Category: X`) is
# generated, so 200 tickets take ~1-2 minutes. Target: ≥ 90%.

# %%
import random
from collections import Counter

random.seed(42)
val_sample = random.sample(range(len(val_dataset)), 200)
correct, invalid, confusions = 0, 0, Counter()

for i in val_sample:
    ex = val_dataset[i]
    msgs = ex["messages"][:2]  # system + user (no answer)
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
#
# Record the training summary for the evaluation report.

# %%
import json

metrics = {
    "model": MODEL_NAME,
    "hub_model_id": HUB_MODEL_ID,
    "lora_rank": 16,
    "epochs": training_args.num_train_epochs,
    "learning_rate": training_args.learning_rate,
    "effective_batch_size": training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps,
    "train_examples": len(train_dataset),
    "val_examples": len(val_dataset),
    "final_train_loss": trainer.state.log_history[-1].get("train_loss", "N/A"),
    "val_classification_accuracy": round(val_accuracy, 4),
    "wandb_url": wandb.run.get_url() if wandb.run else "N/A",
}

print("\n📊 Training Summary:")
print(json.dumps(metrics, indent=2))

# Save metrics
with open("sft_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

wandb.finish()
print("\n✅ Stage 2 complete! Model saved to HuggingFace Hub.")
print("   Next: Stage 3 — DPO alignment (can run in the same Kaggle session)")
