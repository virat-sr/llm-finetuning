# %% [markdown]
# # Stage 4: Quantization (Kaggle)
#
# **What this does:** Export the DPO-aligned model to GGUF Q8_0 and Q4_K_M
# using Unsloth's built-in GGUF export. No llama.cpp clone needed.
#
# **Runs on:** Kaggle Notebook with T4 GPU
#
# **Time:** ~5-10 minutes
#
# ## Setup Instructions (Kaggle)
# 1. Same as Stages 2-3 — GPU T4, secrets for HF_TOKEN
# 2. Add the fine-tune-data dataset (for validation tickets)

# %% [markdown]
# ## Step 0: Install Dependencies

# %%
!pip install -q unsloth huggingface_hub

# %% [markdown]
# ## Step 1: Login to HuggingFace

# %%
import os
from huggingface_hub import login
from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
login(token=secrets.get_secret("HF_TOKEN"))
print("✅ Logged in to HuggingFace")

# %% [markdown]
# ## Step 2: Load the DPO Model
#
# Load the aligned model from HuggingFace Hub — same as end of Stage 3.

# %%
from unsloth import FastLanguageModel
import torch

DPO_MODEL = "hadeis/customer-support-qwen25-3b-dpo"
HF_USERNAME = "hadeis"
MAX_SEQ_LENGTH = 1024

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=DPO_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)

print(f"✅ Loaded {DPO_MODEL}")

# %% [markdown]
# ## Step 3: Export to GGUF
#
# Unsloth handles the full conversion pipeline internally:
# HuggingFace safetensors → GGUF F16 → quantize to target format.
#
# We export two versions:
# - **Q8_0**: 8-bit, ~3.1GB, highest quality quantized format
# - **Q4_K_M**: 4-bit, ~1.8GB, best size/quality balance for serving
#
# Both get pushed directly to HuggingFace Hub.

# %%
GGUF_REPO = f"{HF_USERNAME}/customer-support-qwen25-3b-gguf"

# Export Q8_0
print("🗜️ Exporting Q8_0...")
model.save_pretrained_gguf(
    "gguf-q8",
    tokenizer,
    quantization_method="q8_0",
)
print("✅ Q8_0 export done")

# Export Q4_K_M
print("🗜️ Exporting Q4_K_M...")
model.save_pretrained_gguf(
    "gguf-q4km",
    tokenizer,
    quantization_method="q4_k_m",
)
print("✅ Q4_K_M export done")

# %% [markdown]
# ## Step 4: Check file sizes

# %%
import glob

for pattern in ["gguf-q8/*.gguf", "gguf-q4km/*.gguf"]:
    for f in glob.glob(pattern):
        size_gb = os.path.getsize(f) / (1024**3)
        print(f"  {f}: {size_gb:.2f} GB")

# %% [markdown]
# ## Step 5: Push GGUFs to HuggingFace Hub
#
# Upload both quantized models to a single repo so they're easy to download.

# %%
from huggingface_hub import HfApi

api = HfApi()

# Create the repo if it doesn't exist
api.create_repo(GGUF_REPO, exist_ok=True)

# Upload Q8_0
for f in glob.glob("gguf-q8/*.gguf"):
    print(f"⬆️ Uploading {f}...")
    api.upload_file(
        path_or_fileobj=f,
        path_in_repo=os.path.basename(f).replace("unsloth", "customer-support-3b"),
        repo_id=GGUF_REPO,
    )

# Upload Q4_K_M
for f in glob.glob("gguf-q4km/*.gguf"):
    print(f"⬆️ Uploading {f}...")
    api.upload_file(
        path_or_fileobj=f,
        path_in_repo=os.path.basename(f).replace("unsloth", "customer-support-3b"),
        repo_id=GGUF_REPO,
    )

print(f"✅ GGUFs uploaded to: https://huggingface.co/{GGUF_REPO}")

# %% [markdown]
# ## Step 6: Validate — Inference with the DPO Model
#
# Run test tickets through the model to verify it still works correctly
# after the full pipeline (SFT → DPO → quantize).
# We use the GPU-loaded model here (faster than loading GGUF on Kaggle).

# %%
FastLanguageModel.for_inference(model)

SYSTEM_PROMPT = (
    "You are a customer support agent. For each ticket, provide:\n"
    "1. Category (e.g., BILLING, ORDER, REFUND, ACCOUNT, DELIVERY, SUBSCRIPTION)\n"
    "2. A helpful, professional response.\n"
    "Be specific, actionable, and empathetic."
)

test_tickets = [
    "I was charged twice for order #12345",
    "I want a refund for the damaged product I received",
    "My subscription renewed but I wanted to cancel",
    "The delivery is 5 days late and nobody is responding",
    "I need to update the billing address on my account",
]

print("🧪 Validation — DPO Model Responses:\n")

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
# ## Step 7: Save Metrics

# %%
import json

q8_files = glob.glob("gguf-q8/*.gguf")
q4_files = glob.glob("gguf-q4km/*.gguf")

q8_gb = os.path.getsize(q8_files[0]) / (1024**3) if q8_files else 0
q4_gb = os.path.getsize(q4_files[0]) / (1024**3) if q4_files else 0

metrics = {
    "stage": "Quantization",
    "source_model": DPO_MODEL,
    "gguf_repo": GGUF_REPO,
    "q8_0_size_gb": round(q8_gb, 2),
    "q4_k_m_size_gb": round(q4_gb, 2),
    "formats": ["Q8_0", "Q4_K_M"],
    "format": "GGUF",
}

print("\n📊 Quantization Summary:")
print(json.dumps(metrics, indent=2))

with open("quantization_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\n✅ Stage 4 complete! Quantized GGUFs on HuggingFace Hub.")
print(f"   Repo: https://huggingface.co/{GGUF_REPO}")
print(f"   Next: Stage 5 — Serving")
print(f"   Download Q4_K_M locally and run:")
print(f"   ollama create customer-support -f Modelfile")
print(f"   ollama serve")
