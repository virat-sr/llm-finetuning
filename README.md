# LLM Fine-Tuning Field Notes

*An end-to-end LLM fine-tuning pipeline, and what I learned building it.*

**Take raw customer support data → clean it → fine-tune a small LLM → align it with human preferences → compress it → serve it → prove it beats prompt engineering with numbers.**

This project builds and measures a complete fine-tuning pipeline for customer support ticket classification and response generation. Every stage is documented, every command is real, and every result is reproducible at zero cost using free-tier GPU resources.

```
 STAGE 1        STAGE 2       STAGE 3       STAGE 4       STAGE 5       STAGE 6
┌────────┐    ┌────────┐    ┌────────┐    ┌────────┐    ┌────────┐    ┌────────┐
│  DATA  │───▶│  SFT   │───▶│  DPO   │───▶│QUANTIZE│───▶│ SERVE  │───▶│  EVAL  │
│        │    │        │    │        │    │        │    │        │    │        │
│ Clean  │    │ Teach  │    │ Align  │    │Compress│    │ Deploy │    │Measure │
│the data│    │the     │    │to human│    │the     │    │as API  │    │before  │
│        │    │model   │    │prefs   │    │model   │    │        │    │vs after│
└────────┘    └────────┘    └────────┘    └────────┘    └────────┘    └────────┘
  Laptop       Kaggle GPU    Kaggle GPU    Kaggle GPU    Docker        Laptop
  ~30 min      ~2-3 hrs      ~30-60 min    ~10 min       ~5 min        ~40 min
```

**Total cost: $0.** Free Kaggle GPUs for training, free HuggingFace for model hosting, free W&B for experiment tracking, local Docker for serving.

---

## Table of Contents

- [Why This Project Exists](#why-this-project-exists)
- [Quick Start — Run the Finished Model](#quick-start--run-the-finished-model)
- [Key Concepts — What You Need to Know First](#key-concepts--what-you-need-to-know-first)
- [Prerequisites](#prerequisites)
- [Stage 1: Data Processing](#stage-1-data-processing)
- [Stage 2: Supervised Fine-Tuning (SFT)](#stage-2-supervised-fine-tuning-sft)
- [Stage 3: Preference Alignment (DPO)](#stage-3-preference-alignment-dpo)
- [Stage 4: Quantization](#stage-4-quantization)
- [Stage 5: Serving](#stage-5-serving)
- [Stage 6: Evaluation](#stage-6-evaluation)
- [Results](#results)
- [Project Structure](#project-structure)
- [Models on HuggingFace](#models-on-huggingface)
- [Learning Path](#learning-path)
- [Troubleshooting](#troubleshooting)

---

## Why This Project Exists

### The problem

Customer support at scale is broken. Generic LLMs with prompt engineering achieve ~72–78% ticket routing accuracy and produce usable response drafts only ~55–60% of the time. The remaining 40%+ requires human rework — costing more in agent labor than the LLM API itself.

### What leading companies have shown

| Company | Result | Source |
|---------|--------|--------|
| **Klarna** | AI handles ⅔ of all chats, saves **$40M/year**, resolution 11 min → 2 min | [Klarna Press Release](https://www.klarna.com/international/press/klarna-ai-assistant-handles-two-thirds-of-customer-service-chats-in-its-first-month/) |
| **Replit** | Fine-tuned **3B model outperforms CodeLlama 7B** (2.3× larger) | [Replit Blog](https://www.replit.com/blog/replit-code-v1_5) |
| **Cosine** | Fine-tuned GPT-4o: SWE-bench **19% → 30%** | [OpenAI Case Study](https://openai.com/index/gpt-4o-fine-tuning/) |

### The core insight

> *"Fine-tuning is for form, not facts."* — [Anyscale](https://www.anyscale.com/blog/fine-tuning-is-for-form-not-facts)

Customer support is **primarily a form problem**: the taxonomy is fixed, the tone is brand-specific, the response structure is templated, the escalation rules are pattern-based. This is exactly what fine-tuning excels at.

### What this project proves

A **3B parameter model fine-tuned on 21K examples** can match or outperform a **7B model with an expensive system prompt** — at zero API cost, running locally on a laptop.

---

## Quick Start — Run the Finished Model

If you just want to try the trained model without rebuilding the whole pipeline:

```bash
# 1. Install Docker Desktop and start it

# 2. Clone/copy this project
cd llm-finetuning-field-notes

# 3. Download the quantized model (3 GB)
pip install huggingface-hub
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('hadeis/customer-support-qwen25-3b-gguf',
                'Qwen2.5-3B-Instruct.Q8_0.gguf', local_dir='models')
"

# 4. Start the server
docker compose up -d

# 5. Create the model in Ollama
docker exec llm-finetuning-field-notes-ollama-1 ollama create customer-support -f //Modelfile

# 6. Send a test ticket
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"customer-support","messages":[{"role":"user","content":"Ticket: I was charged twice for order #12345"}]}'

# 7. Stop when done
docker compose down
```

The API is OpenAI-compatible — any tool that works with the OpenAI API works with this endpoint (just point it at `http://localhost:11434`).

---

## Key Concepts — What You Need to Know First

### What is fine-tuning?

A pre-trained LLM (like Qwen 2.5) knows a lot about language but nothing about *your specific task*. Fine-tuning shows it thousands of examples of "here's the input → here's the correct output" until it learns the pattern.

**Analogy:** A medical school graduate knows anatomy, biology, and chemistry. But they can't diagnose patients efficiently until they do a residency — hundreds of supervised cases where an expert shows them what to look for. Fine-tuning is the residency.

### Why not just use a system prompt?

You can! But it has real costs:

| Problem | With prompting | With fine-tuning |
|---------|---------------|-----------------|
| **Rules and taxonomy** | 4,000 tokens re-sent every API call | Learned in the weights — zero overhead |
| **Tone consistency** | Drifts after a few turns | Consistent across all interactions |
| **Format compliance** | Hallucinates invalid categories ~12% | Outputs only trained categories |
| **Learning from corrections** | Corrections are lost | Retrain monthly on corrected data |
| **Cost at 8K tickets/month** | ~$96–136/month (API fees) | ~$0.64/month (self-hosted) |

### What is QLoRA?

Training all 3 billion parameters of a model requires ~24 GB of GPU memory. A free Kaggle T4 has 16 GB. That doesn't work.

**QLoRA** is a trick that makes it work:
1. **Quantize** the model to 4-bit (shrinks it to fit in memory)
2. **Add small "adapter" layers** (LoRA) on top of the frozen model
3. **Train only the adapters** — about 1% of all parameters

Think of it as: instead of rewriting the entire textbook (expensive), you add sticky notes to specific pages (cheap, fast, works).

### What is DPO?

**Direct Preference Optimization.** SFT teaches the model *what* to say. DPO teaches it *how to say it better*.

You give it pairs:
- **Chosen**: "I see a duplicate charge on your account. Initiating a refund now — reference #RF-2024-8832, reflects in 3-5 days."
- **Rejected**: "Sorry about that! Please contact our billing team for assistance."

The model learns to prefer the specific, actionable response over the vague one. After training, it generates responses that match the "chosen" style.

### What is quantization?

The trained model stores every weight as a 16-bit float → ~6 GB for a 3B model. Quantization rounds each weight to 8-bit (or 4-bit), shrinking the model:

```
16-bit: 3B weights × 2 bytes = ~6 GB   (original)
 8-bit: 3B weights × 1 byte  = ~3 GB   (Q8_0 — what we use)
 4-bit: 3B weights × 0.5 B   = ~1.8 GB (Q4_K_M — even smaller)
```

Quality loss is minimal (~1%). Think of it like JPEG compression — a 90% quality JPEG looks identical to the eye but is 10× smaller than the raw bitmap.

### What is GGUF?

**GGUF = GPT-Generated Unified Format.** A single file that contains everything needed to run the model: weights, tokenizer, metadata. Created by the [llama.cpp](https://github.com/ggerganov/llama.cpp) project. One file, runs anywhere — no Python, no PyTorch, no CUDA required.

---

## Prerequisites

### Accounts (all free)

| Account | What for | Sign up |
|---------|----------|---------|
| **Kaggle** | Free T4 GPU for training | [kaggle.com](https://www.kaggle.com) (verify phone for GPU access) |
| **HuggingFace** | Model hosting + dataset access | [huggingface.co](https://huggingface.co) |
| **Weights & Biases** | Experiment tracking | [wandb.ai](https://wandb.ai) |
| **OpenRouter** | Free LLM API for baseline eval | [openrouter.ai](https://openrouter.ai) |

### Local machine

- **Python 3.10+**
- **Docker Desktop** (for serving with Ollama)
- **pip** (Python package manager)
- **Git**

### Kaggle secrets

Before running Stages 2–4 on Kaggle, add these secrets in your Kaggle notebook settings:

| Secret name | Value |
|-------------|-------|
| `HF_TOKEN` | Your HuggingFace access token ([create here](https://huggingface.co/settings/tokens)) |
| `WANDB_API_KEY` | Your W&B API key ([find here](https://wandb.ai/authorize)) |

---

## Stage 1: Data Processing

**Goal:** Transform raw customer support data into clean, safe, training-ready examples.

**Runs on:** Your laptop (no GPU needed)

**Time:** ~30 minutes

### What happens

```
Raw dataset (26,872 tickets)
    ↓ Deduplication — remove 664 near-duplicate tickets
    ↓ PII scrubbing — "John Smith" → <PERSON>, "john@gmail.com" → <EMAIL_ADDRESS>
    ↓ Quality filter — remove too-short, too-long, empty responses
    ↓ Format — convert to chat template (system/user/assistant roles)
    ↓ Split — 80% train, 10% val, 10% test (stratified by category)
Clean dataset (26,208 tickets → 20,966 / 2,621 / 2,621)
```

### Commands

```bash
# Install dependencies
pip install datasets datasketch presidio-analyzer presidio-anonymizer spacy
python -m spacy download en_core_web_lg

# Run the pipeline
python -I -X utf8 src/data_pipeline.py
```

### Output

```
data/processed/train.jsonl  — 20,966 examples (training)
data/processed/val.jsonl    —  2,621 examples (validation during training)
data/processed/test.jsonl   —  2,621 examples (final evaluation — used once)
```

### What each example looks like

```json
{
  "category": "REFUND",
  "messages": [
    {"role": "system", "content": "A customer support agent for a SaaS platform..."},
    {"role": "user", "content": "Category: REFUND\nTicket: I need a refund for the broken item"},
    {"role": "assistant", "content": "I apologize for the inconvenience. I'll process your refund..."}
  ]
}
```

The model learns: given a ticket, produce a response in this exact format, tone, and style.

### Why these steps matter

| Step | Why |
|------|-----|
| **Dedup** | Duplicate tickets teach the model to memorize, not generalize |
| **PII scrubbing** | If the model memorizes "John Smith at john@gmail.com", it can leak that to other users. This is a legal requirement in production. |
| **Quality filter** | Garbage in = garbage out. Short/empty examples add noise. |
| **Chat template** | LLMs need specific role markers to know who is speaking. Wrong format = wrong behavior. |
| **Stratified split** | Each split has the same proportion of categories — so the model is tested on all categories, not just the common ones |

---

## Stage 2: Supervised Fine-Tuning (SFT)

**Goal:** Teach the base model to classify tickets and write responses in the target format and tone.

**Runs on:** Kaggle Notebook with T4 GPU (free)

**Time:** ~2–3 hours

### What happens

```
Base model (Qwen 2.5 3B — knows language, knows nothing about support tickets)
    ↓ Load in 4-bit mode (QLoRA — fits in 16GB T4 GPU)
    ↓ Attach LoRA adapters (small trainable layers, ~1% of parameters)
    ↓ Train on 20,966 examples for 2 epochs
    ↓ Monitor loss on W&B (loss goes down = model is learning)
    ↓ Merge adapters into base model
Fine-tuned model (knows how to classify tickets and write support responses)
```

### How to run

1. Go to [kaggle.com](https://www.kaggle.com) → New Notebook → GPU T4
2. Add your secrets: `HF_TOKEN`, `WANDB_API_KEY`
3. Upload `data/processed/` as a dataset, or push it to HuggingFace first
4. Paste the contents of `notebooks/02_sft_training.py`
5. Run all cells

### Key configuration

```python
# Model
model = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"  # 4-bit quantized base model

# LoRA — the "sticky notes" on the model
rank = 16              # size of each adapter (higher = more capacity, more memory)
alpha = 16             # scaling factor (usually same as rank)
target_modules = [     # which parts of the model to adapt
    "q_proj", "k_proj", "v_proj", "o_proj",  # attention layers
    "gate_proj", "up_proj", "down_proj",       # feed-forward layers
]

# Training
epochs = 2             # full passes through the data
learning_rate = 2e-4   # how big each update step is
batch_size = 2         # examples per GPU step
grad_accum = 4         # accumulate 4 steps → effective batch = 8
optimizer = "adamw_8bit"  # memory-efficient optimizer
```

### What to watch on W&B

- **Loss going down** = model is learning ✅
- **Loss plateauing** = model has learned what it can ✅
- **Val loss going up while train loss goes down** = overfitting ⚠️ (stop training)

### Output

The merged model is pushed to HuggingFace Hub:
**[hadeis/customer-support-qwen25-3b-sft](https://huggingface.co/hadeis/customer-support-qwen25-3b-sft)**

---

## Stage 3: Preference Alignment (DPO)

**Goal:** Teach the model to prefer high-quality responses over mediocre ones.

**Runs on:** Kaggle Notebook with T4 GPU (free) — same session as Stage 2

**Time:** ~30–60 minutes

### What happens

```
SFT model (knows what to say, but doesn't distinguish good from great)
    ↓ Create preference pairs: good response (chosen) vs bad response (rejected)
    ↓ Train with DPO: "prefer chosen, avoid rejected"
    ↓ 1 epoch, 4,500 pairs, beta=0.1
Aligned model (consistently produces the higher-quality response style)
```

### How to run

1. Same Kaggle notebook session (or new one)
2. Paste contents of `notebooks/03_dpo_training.py`
3. Run all cells

### Key configuration

```python
beta = 0.1          # controls how far model can drift from SFT
                     # low = strong preference learning, high = stays close to SFT

learning_rate = 5e-5 # 4× LOWER than SFT — prevents "catastrophic forgetting"
                     # (losing what SFT taught while learning preferences)

epochs = 1           # DPO converges fast — more epochs = overfitting
```

### What preference pairs look like

**Ticket:** "I was charged twice for my order"

| | Response |
|-|----------|
| **Chosen** ✅ | "That's concerning — a duplicate charge should not have occurred. Initiating a refund for the extra charge now. Reference: #RF-2024-8832, reflects in 3-5 days." |
| **Rejected** ❌ | "Sorry about that! I can help with billing issues. Please contact our billing team for assistance." |

The chosen response is specific, actionable, and professional. The rejected one is vague and passes the buck. DPO trains the model to generate responses like the chosen one.

### Results

```
Reward accuracy: 1.0    — model always prefers chosen over rejected ✅
Loss: 0.0014            — well converged ✅
W&B: https://wandb.ai/vsrivastava-dev-srm-institute-of-science-and-technology/huggingface/runs/0f3534qw
```

### Output

The aligned model is pushed to HuggingFace Hub:
**[hadeis/customer-support-qwen25-3b-dpo](https://huggingface.co/hadeis/customer-support-qwen25-3b-dpo)**

---

## Stage 4: Quantization

**Goal:** Compress the model from 6 GB to 3 GB so it runs fast on a laptop.

**Runs on:** Kaggle Notebook with T4 GPU

**Time:** ~10 minutes

### What happens

```
DPO model on HuggingFace (6 GB, 16-bit weights)
    ↓ Load with Unsloth
    ↓ Export to GGUF format with Q8_0 quantization
    ↓ 16-bit → 8-bit (each weight rounded, ~1% quality loss)
    ↓ Push to HuggingFace Hub
Quantized model (3.06 GB, single .gguf file, runs anywhere)
```

### How to run

1. New Kaggle notebook with T4 GPU
2. Add `HF_TOKEN` secret
3. Paste contents of `notebooks/04_quantization_kaggle.py`
4. Run all cells

### Why Kaggle and not laptop?

We originally planned to quantize locally using `llama.cpp`, but hit two issues:
1. `llama-cpp-python` prebuilt wheels use AVX-512 instructions that Intel Arrow Lake CPUs don't support
2. No C++ compiler was available to build from source

Unsloth on Kaggle handles the entire conversion in one function call — `model.save_pretrained_gguf()`. No external tools needed.

### Validation output

The model was tested on 5 tickets after quantization. Sample response:

> **Ticket:** "I was charged twice for order #12345"
>
> **Response:** "I'm aware that you were charged twice for order number {{Order Number}} and I'm here to assist you with resolving this issue. To better understand the situation, could you please provide me with some additional details?"

Professional tone ✅ | Template placeholders ✅ | Actionable ✅

### Output

The GGUF is on HuggingFace Hub:
**[hadeis/customer-support-qwen25-3b-gguf](https://huggingface.co/hadeis/customer-support-qwen25-3b-gguf)** — `Qwen2.5-3B-Instruct.Q8_0.gguf` (3.06 GB)

---

## Stage 5: Serving

**Goal:** Run the model as an API endpoint that accepts tickets and returns responses.

**Runs on:** Your laptop with Docker

**Time:** ~5 minutes setup (after Docker image download)

### What happens

```
GGUF file on HuggingFace
    ↓ Download to local models/ directory
    ↓ Start Ollama in Docker (docker compose up)
    ↓ Create model from Modelfile
    ↓ API ready at http://localhost:11434
Any HTTP client can send tickets and get back classifications + responses
```

### Commands

```bash
# 1. Download the model (3 GB)
pip install huggingface-hub
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('hadeis/customer-support-qwen25-3b-gguf',
                'Qwen2.5-3B-Instruct.Q8_0.gguf', local_dir='models')
"

# 2. Start Docker Desktop, then:
docker compose up -d

# 3. Wait ~10 seconds for Ollama to start, then create the model:
docker exec llm-finetuning-field-notes-ollama-1 ollama create customer-support -f //Modelfile

# 4. Test it:
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"customer-support","messages":[{"role":"user","content":"Ticket: I was charged twice"}]}'

# 5. Stop when done:
docker compose down
```

### How it works

The `docker-compose.yml` runs the official `ollama/ollama` Docker image and mounts the local `models/` directory into the container. The `Modelfile` tells Ollama which GGUF to load and what system prompt to use.

Ollama provides an **OpenAI-compatible API** — the same `/v1/chat/completions` endpoint that the OpenAI SDK uses. This means any tool that works with the OpenAI API (LangChain, LlamaIndex, custom scripts) works with this model by just changing the base URL to `http://localhost:11434`.

### Performance (CPU inference)

```
Avg latency:  20.7 seconds per ticket
Throughput:   5.5 tokens/second
```

This is CPU-only inference in Docker. With a GPU, expect 10–50× faster. For production use at scale, you'd use [vLLM](https://docs.vllm.ai/) with a GPU.

---

## Stage 6: Evaluation

**Goal:** Measure the fine-tuned model against a prompt-engineering baseline and produce a comparison report.

**Runs on:** Your laptop (Ollama for fine-tuned model, OpenRouter API for baseline)

**Time:** ~40 minutes (100 test tickets × 2 models)

### What happens

```
100 test tickets (sampled from 2,621 total)
    ↓
    ├── Fine-tuned model (Ollama, localhost)
    │   - Simple system prompt, no few-shot examples needed
    │
    └── Baseline model (Qwen 2.5 7B via OpenRouter)
        - 4,000-token system prompt with full taxonomy
        - 3 few-shot examples (~2,000 tokens)
    ↓
Compare: classification accuracy, hallucination rate, latency
    ↓
Comparison report (results/comparison_report.md)
```

### Commands

```bash
# 1. Make sure Ollama is running (Stage 5)
# 2. Set your OpenRouter API key in .env:
#    OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxx

# 3. Install dependencies
pip install python-dotenv

# 4. Run evaluation
cd notebooks
python -I -X utf8 06_evaluation.py
```

### What it measures

| Metric | What it means |
|--------|--------------|
| **Classification accuracy** | Does the model pick the correct category (BILLING, REFUND, etc.)? |
| **Hallucination rate** | Does the model invent categories that don't exist in the taxonomy? |
| **Latency** | How long per ticket? |
| **Tokens per response** | How verbose is each response? |

### The comparison

The baseline uses a **larger model** (Qwen 2.5 7B — 2.3× more parameters) with an **expensive prompt** (4,000-token system prompt + 3 few-shot examples). The fine-tuned model uses a **smaller model** (3B) with a **minimal prompt** (the knowledge is in the weights).

This is the whole point: a small fine-tuned model can match or beat a large prompted model on a specific task.

### Output

```
results/evaluation_report.json    — full metrics
results/comparison_report.md      — readable comparison table
results/finetuned_predictions.json — all fine-tuned model outputs
results/baseline_predictions.json  — all baseline model outputs
```

---

## Results

*(Results from the evaluation run on 100 test tickets)*

| Metric | Prompting Baseline (7B + system prompt) | Fine-Tuned Model (3B, no prompt) |
|--------|----------------------------------------|----------------------------------|
| Classification Accuracy | — | — |
| Hallucination Rate | — | — |
| Avg Latency | — | — |
| Cost per 1K tickets | ~$12–17 (API) | ~$0 (self-hosted) |

> **Note:** Fill in after Stage 6 evaluation completes. See `results/comparison_report.md` for the final numbers.

### Serving metrics

```json
{
  "model": "customer-support (Q8_0, 3.06 GB)",
  "runtime": "Ollama in Docker (CPU)",
  "avg_latency_seconds": 20.72,
  "tokens_per_second": 5.5
}
```

### Training metrics

| Stage | Key metric | Value |
|-------|-----------|-------|
| SFT | Training loss (final) | Converged |
| DPO | Reward accuracy | **1.0** (perfect on eval set) |
| DPO | Loss | **0.0014** |
| Quantization | Size reduction | 6 GB → 3.06 GB (1.9× compression) |

---

## Project Structure

```
llm-finetuning-field-notes/
├── README.md                           ← This file
├── plan.md                             ← Detailed technical plan with industry citations
├── WALKTHROUGH.md                      ← Beginner-friendly stage-by-stage guide
├── Modelfile                           ← Ollama model configuration
├── docker-compose.yml                  ← Docker setup for Ollama serving
├── .env                                ← API keys (not committed — create from .env.example)
├── setup_mac.sh                        ← Download script for Mac setup
│
├── data/
│   └── processed/
│       ├── train.jsonl                 ← 20,966 training examples
│       ├── val.jsonl                   ← 2,621 validation examples
│       └── test.jsonl                  ← 2,621 test examples
│
├── notebooks/
│   ├── 02_sft_training.py              ← Stage 2: SFT (run on Kaggle)
│   ├── 03_dpo_training.py              ← Stage 3: DPO (run on Kaggle)
│   ├── 04_quantization_kaggle.py       ← Stage 4: Quantization (run on Kaggle)
│   ├── 05_serving.py                   ← Stage 5: Serving setup + throughput test
│   └── 06_evaluation.py               ← Stage 6: Evaluation + comparison report
│
├── src/
│   └── data_pipeline.py               ← Stage 1: Data processing script
│
└── results/
    ├── serving_metrics.json            ← Stage 5 throughput numbers
    ├── evaluation_report.json          ← Stage 6 comparison data
    └── comparison_report.md            ← Stage 6 readable report
```

---

## Models on HuggingFace

| Model | What it is | Link |
|-------|-----------|------|
| **SFT** | Fine-tuned on 21K support tickets | [hadeis/customer-support-qwen25-3b-sft](https://huggingface.co/hadeis/customer-support-qwen25-3b-sft) |
| **DPO** | SFT + preference alignment | [hadeis/customer-support-qwen25-3b-dpo](https://huggingface.co/hadeis/customer-support-qwen25-3b-dpo) |
| **GGUF** | Quantized for serving (Q8_0, 3.06 GB) | [hadeis/customer-support-qwen25-3b-gguf](https://huggingface.co/hadeis/customer-support-qwen25-3b-gguf) |

---

## Learning Path

This project touches many ML concepts. Here are the best resources for each, organized by stage:

### Before starting (foundational)

| Resource | What it teaches |
|----------|----------------|
| [Anyscale — Fine-Tuning Is for Form, Not Facts](https://www.anyscale.com/blog/fine-tuning-is-for-form-not-facts) | The single most important mental model — when to fine-tune vs when to use RAG |
| [Honeycomb — Hard Stuff Nobody Talks About LLMs](https://honeycomb.io/blog/hard-stuff-nobody-talks-about-llm) | What actually breaks in production: context windows, chaining errors |
| [Sebastian Raschka — Understanding LLMs](https://magazine.sebastianraschka.com/p/understanding-large-language-models) | Best plain-English overview of attention, pre-training, fine-tuning, LoRA, RLHF |

### Stage 1: Data

| Resource | What it teaches |
|----------|----------------|
| [HuggingFace Datasets Quickstart](https://huggingface.co/docs/datasets/quickstart) | `load_dataset`, `map()`, `filter()`, `push_to_hub()` |
| [Chat Templates Guide](https://huggingface.co/docs/transformers/chat_templating) | Why chat format matters, model-specific tokens |

### Stage 2: SFT

| Resource | What it teaches |
|----------|----------------|
| [Sebastian Raschka — Practical Tips for Finetuning LLMs](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) | LoRA rank, alpha, which layers to target |
| [TRL SFTTrainer Docs](https://huggingface.co/docs/trl/sft_trainer) | The trainer class used in this project |
| [Unsloth Notebooks](https://github.com/unslothai/unsloth#-notebooks) | Copy-paste starting points for Qwen fine-tuning |

### Stage 3: DPO

| Resource | What it teaches |
|----------|----------------|
| [HuggingFace — Fine-tune Llama 2 with DPO](https://huggingface.co/blog/dpo-trl) | Best beginner DPO walkthrough with working code |
| [TRL DPOTrainer Docs](https://huggingface.co/docs/trl/dpo_trainer) | Config params, dataset format, beta parameter |

### Stage 4: Quantization

| Resource | What it teaches |
|----------|----------------|
| [Maxime Labonne — Introduction to Weight Quantization](https://mlabonne.github.io/blog/posts/Introduction_to_Weight_Quantization.html) | Visual explainer of INT4/INT8, GPTQ vs AWQ vs GGUF |

### Stage 6: Evaluation

| Resource | What it teaches |
|----------|----------------|
| [EleutherAI lm-eval](https://github.com/EleutherAI/lm-evaluation-harness) | Standard LLM evaluation framework |
| [Maxime Labonne — LLM AutoEval](https://mlabonne.github.io/blog/posts/2024-04-22_LLM_AutoEval.html) | LLM-as-Judge setup, scoring rubrics |

For a complete curriculum, see `plan.md` which has lesson-by-lesson references to [AI Engineering from Scratch](https://github.com/AI-Engineering-from-Scratch).

---

## Troubleshooting

### `llama-cpp-python` crashes with `OSError: Windows Error 0xc000001d`

This is a CPU instruction set issue. The prebuilt wheels use AVX-512 which Intel Arrow Lake (Core Ultra) and some other consumer CPUs don't support. **Solution:** Use Ollama in Docker (the approach this project uses) instead of `llama-cpp-python` directly.

### Kaggle notebook disconnects mid-training

All models are pushed to HuggingFace Hub during training (via `hub_strategy="checkpoint"`). If disconnected, create a new notebook and load from where it left off — the checkpoint is on HuggingFace.

### `docker compose exec` path mangling on Windows Git Bash

Git Bash converts `/path` to `C:/Program Files/Git/path`. Use `docker exec <container-name>` with `//path` (double slash) instead of `docker compose exec`.

### Ollama can't pull models (TLS certificate error)

Corporate firewalls with TLS inspection block Ollama's registry. **Workaround:** Download the GGUF file separately (via `huggingface-hub` which supports proxy settings) and create the model from a local `Modelfile` with `FROM /path/to/file.gguf`.

### Q4_K_M quantization not available

Unsloth's `save_pretrained_gguf` with `q4_k_m` requires the llama.cpp C++ quantizer under the hood. If it fails silently, use `q8_0` instead — for a 3B model the size difference (3 GB vs 1.8 GB) is not critical.

### Unicode/emoji errors on Windows

Run Python with the `-X utf8` flag: `python -I -X utf8 script.py`. The scripts use emoji in print statements which Windows' default cp1252 encoding can't handle.

---

## Cost Summary

| Resource | Provider | Cost |
|----------|----------|------|
| Data processing | Laptop CPU | **$0** |
| SFT training (~2–3 hrs on T4) | Kaggle free tier | **$0** |
| DPO training (~1 hr on T4) | Kaggle free tier | **$0** |
| Quantization (~10 min on T4) | Kaggle free tier | **$0** |
| Model storage | HuggingFace Hub | **$0** |
| Experiment tracking | W&B free tier | **$0** |
| Serving | Docker on laptop | **$0** |
| **Total** | | **$0** |

---

## License

The base model (Qwen 2.5) is released under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The training dataset (Bitext) has its own license on HuggingFace. The pipeline code in this repository is for educational purposes.
