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

VERSION = "v3"
DPO_MODEL = f"hadeis/customer-support-qwen25-3b-dpo-{VERSION}"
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
GGUF_REPO = f"{HF_USERNAME}/customer-support-qwen25-3b-gguf-{VERSION}"  # earlier repos stay untouched
# Fixed file names so Stage 5/6 (Modelfile, setup_mac.sh, Kaggle eval) can reference them
GGUF_NAMES = {"gguf-q8": ("Q8_0", f"customer-support-3b-{VERSION}.Q8_0.gguf"),
              "gguf-q4km": ("Q4_K_M", f"customer-support-3b-{VERSION}.Q4_K_M.gguf")}


def find_gguf(folder, quant):
    """Locate the exported GGUF for `quant`.

    Unsloth writes save_pretrained_gguf("X") output to `X_gguf/`, not `X/`, and when
    /kaggle/working is low on disk it redirects to /tmp/unsloth_saves/X_gguf/ (not kept
    as kernel output). Matching on the quant suffix skips the intermediate F16 GGUF.
    """
    import glob
    for pattern in (f"{folder}/*{quant}.gguf",
                    f"{folder}_gguf/*{quant}.gguf",
                    f"/tmp/unsloth_saves/{folder}_gguf/*{quant}.gguf"):
        files = glob.glob(pattern)
        if files:
            assert len(files) == 1, f"Expected one {quant} .gguf, found {files}"
            return files[0]
    return None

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

for folder, (quant, _) in GGUF_NAMES.items():
    f = find_gguf(folder, quant)
    if f:
        print(f"  {f}: {os.path.getsize(f) / (1024**3):.2f} GB")
    else:
        print(f"  ⚠️  {quant}: not found")

# %% [markdown]
# ## Step 5: Push GGUFs to HuggingFace Hub
#
# Upload both quantized models to a single repo so they're easy to download.

# %%
from huggingface_hub import HfApi

api = HfApi()

# Create the repo if it doesn't exist
api.create_repo(GGUF_REPO, exist_ok=True)

# Upload Q8_0 and Q4_K_M under fixed names
for folder, (quant, name) in GGUF_NAMES.items():
    path = find_gguf(folder, quant)
    if path is None:
        # Fail loudly: v2's first run skipped both uploads silently because Unsloth
        # writes to `<folder>_gguf/` (or /tmp/unsloth_saves/) rather than `<folder>/`.
        raise FileNotFoundError(f"No {quant} .gguf found for {folder} (see README Troubleshooting)")
    print(f"⬆️ Uploading {path} → {name}...")
    api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=GGUF_REPO)

repo_files = api.list_repo_files(GGUF_REPO)
missing = [name for _, name in GGUF_NAMES.values() if name not in repo_files]
assert not missing, f"Upload incomplete, missing on Hub: {missing}"
print(f"✅ GGUFs uploaded to: https://huggingface.co/{GGUF_REPO}")

# %% [markdown]
# ## Step 6: Validate — Inference with the DPO Model
#
# Run test tickets through the model to verify it still works correctly
# after the full pipeline (SFT → DPO → quantize).
# We use the GPU-loaded model here (faster than loading GGUF on Kaggle).

# %%
FastLanguageModel.for_inference(model)

# Shared v2 prompt (copy of src/formatting.py — must match training)
CATEGORIES = ("ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK", "INVOICE",
              "ORDER", "PAYMENT", "REFUND", "SHIPPING", "SUBSCRIPTION")
SYSTEM_PROMPT = (
    "You are a customer support agent for a SaaS platform. "
    "Classify the ticket into exactly one category: " + ", ".join(CATEGORIES) +
    ". Reply in this format:\nCategory: <CATEGORY>\n\n"
    "<a helpful, professional response to the customer>"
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

q8_file = find_gguf("gguf-q8", "Q8_0")
q4_file = find_gguf("gguf-q4km", "Q4_K_M")

q8_gb = os.path.getsize(q8_file) / (1024**3) if q8_file else 0
q4_gb = os.path.getsize(q4_file) / (1024**3) if q4_file else 0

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
print(f"   Serve Q4_K_M ({GGUF_NAMES['gguf-q4km'][1]}): ./setup_mac.sh locally,")
print(f"   or evaluate on Kaggle with notebooks/06_evaluation_kaggle.ipynb")
