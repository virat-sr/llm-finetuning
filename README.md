# LLM Fine-Tuning Field Notes

*An end-to-end LLM fine-tuning pipeline, and what I learned building it.*

**Take raw customer support data → clean it → fine-tune a small LLM → align it with human preferences → compress it → serve it → measure it against prompt engineering with numbers.**

This project builds and measures a complete fine-tuning pipeline for customer support ticket classification and response generation. Every stage is documented, every command is real, and every result is reproducible at zero cost using free-tier GPU resources.

### Results at a glance (v3, 300 held-out test tickets)

Fine-tuned Qwen 2.5 3B (SFT + DPO, GGUF Q4_K_M) vs **the same base model** with a 422-token few-shot prompt:

| Metric | Prompted baseline | Fine-tuned v3 |
|--------|------------------:|--------------:|
| Classification accuracy (strict `Category: X` first line) | 72.7% | **91.7%** |
| Prompt size per ticket | 422 tokens | **74 tokens** |
| Avg latency (Kaggle T4, Ollama) | 0.8 s | **0.6 s** |
| Reply ROUGE-L vs reference | 0.205 | **0.442** |
| Pairwise judge wins, Llama 3.1 8B (both A/B orders) | **237** | 13 |
| Pairwise judge wins, Gemma 2 9B (both A/B orders) | **153** | 84 |
| Invalid format rate | **0.0%** | 7.7% |

**Solved:** ticket routing. **Not solved:** reply quality. Replies came out accurate but curt, and ROUGE-L rated them higher while both judges preferred the baseline. Full analysis in [Results](#results).

### Run it on Kaggle (public notebooks, in pipeline order)

| Stage | Notebook | What it does |
|-------|----------|--------------|
| 1b | [stage1b-rewrite-v3](https://www.kaggle.com/code/viratsr/stage1b-rewrite-v3) | LLM rewrite of training replies with Qwen 2.5 7B (Ollama on T4 ×2) |
| 2 | [stage2-sft-v3](https://www.kaggle.com/code/viratsr/stage2-sft-v3) | Supervised fine-tuning with QLoRA (Unsloth) |
| 3 | [stage3-dpo-v3](https://www.kaggle.com/code/viratsr/stage3-dpo-v3) | DPO preference alignment |
| 4 | [stage4-quant-v3](https://www.kaggle.com/code/viratsr/stage4-quant-v3) | Merge + GGUF export (Q8_0, Q4_K_M) |
| 6 | [stage6-eval](https://www.kaggle.com/code/viratsr/stage6-eval) | Accuracy, ROUGE-L and order-swapped LLM-as-a-judge evaluation |

To run them yourself: upload `data/processed_v3/` (plus `src/formatting.py` and `notebooks/06_evaluation.py` for Stage 6) as a Kaggle dataset, attach it, and add the `HF_TOKEN` / `WANDB_API_KEY` secrets.

```
 STAGE 1        STAGE 2       STAGE 3       STAGE 4       STAGE 5       STAGE 6
┌────────┐    ┌────────┐    ┌────────┐    ┌────────┐    ┌────────┐    ┌────────┐
│  DATA  │───▶│  SFT   │───▶│  DPO   │───▶│QUANTIZE│───▶│ SERVE  │───▶│  EVAL  │
│        │    │        │    │        │    │        │    │        │    │        │
│ Clean  │    │ Teach  │    │ Align  │    │Compress│    │ Deploy │    │Measure │
│the data│    │the     │    │to human│    │the     │    │as API  │    │before  │
│        │    │model   │    │prefs   │    │model   │    │        │    │vs after│
└────────┘    └────────┘    └────────┘    └────────┘    └────────┘    └────────┘
  Laptop       Kaggle GPU    Kaggle GPU    Kaggle GPU    Laptop        Laptop or
                                                         (Ollama)      Kaggle GPU
  ~30 min      ~1 hr         ~30-60 min    ~10 min       ~5 min        ~40 / ~15 min
```

**Total cost: $0.** Free Kaggle GPUs for training (and optionally evaluation), free HuggingFace for model hosting, free W&B for experiment tracking, and Ollama on your laptop (native or Docker) for serving and evaluation.

**Setup is hybrid:** training (Stages 2–4) needs a GPU, so it runs on Kaggle. Data processing and serving run locally. Evaluation runs either locally or on Kaggle with `notebooks/06_evaluation_kaggle.ipynb`.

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

A **3B model fine-tuned on 21K examples** should classify tickets and write on-brand replies better than **the same 3B model (Qwen2.5-3B-Instruct) with a few-shot system prompt**, at zero API cost. Using the same base model for both means the comparison measures only what fine-tuning adds.

> **Status:** v3 meets the claim on **classification** (91.7% vs 72.7%) but **not on replies**: both judges preferred the prompted baseline's replies. v1 never learned to output a category; v2 fixed that; v3 cleaned the training replies and over-shortened them. See [Results](#results) for the numbers and what went wrong.

---

## Quick Start — Run the Finished Model

If you just want to try the trained model without rebuilding the whole pipeline:

```bash
# Mac: installs a venv, downloads the GGUF, creates the Ollama models
brew install ollama && brew services start ollama
./setup_mac.sh                     # v2 model (after retraining)
# MODEL_VERSION=v1 ./setup_mac.sh  # original v1 model

# Send a test ticket
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"customer-support","messages":[{"role":"user","content":"Ticket: I was charged twice for order #12345"}]}'
```

<details><summary>Docker instead of native Ollama (Linux/Windows; CPU-only on Mac)</summary>

```bash
# Download the GGUF named in Modelfile's FROM line into models/, then:
docker compose up -d
docker exec llm-finetuning-field-notes-ollama-1 ollama create customer-support -f //Modelfile
docker compose down   # when done
```
</details>

The API is OpenAI-compatible: any tool that works with the OpenAI API works with this endpoint (just point it at `http://localhost:11434`).

---

## Key Concepts — What You Need to Know First

### What is fine-tuning?

A pre-trained LLM (like Qwen 2.5) knows a lot about language but nothing about *your specific task*. Fine-tuning shows it thousands of examples of "here's the input → here's the correct output" until it learns the pattern.

**Analogy:** A medical school graduate knows anatomy, biology, and chemistry. But they can't diagnose patients efficiently until they do a residency — hundreds of supervised cases where an expert shows them what to look for. Fine-tuning is the residency.

### Why not just use a system prompt?

You can! But it has real costs:

| Problem | With prompting | With fine-tuning |
|---------|---------------|-----------------|
| **Rules and taxonomy** | ~420-token taxonomy + few-shot prompt re-sent every call | Learned in the weights: ~75-token prompt |
| **Tone consistency** | Drifts after a few turns | Consistent across all interactions |
| **Format compliance** | Depends on the prompt (our 3B baseline: 98–100% valid) | Trained to always start with `Category: X` (v2) |
| **Learning from corrections** | Corrections are lost | Retrain monthly on corrected data |
| **Cost** | API fees if hosted; more prompt tokens per ticket if self-hosted | Self-hosted, short prompt |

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

### Local machine

- **Python 3.10+**
- **Ollama** (`brew install ollama` on Mac, which uses the Apple GPU), or **Docker Desktop** to run Ollama in a container (CPU-only on Mac)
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
data/processed_v2/train.jsonl  — 20,966 examples (training)
data/processed_v2/val.jsonl    —  2,621 examples (validation during training)
data/processed_v2/test.jsonl   —  2,621 examples (final evaluation)
```

Already have v1 data in `data/processed/`? Convert it without rerunning the pipeline (same splits, so the same test tickets):

```bash
python3 -I src/reformat_v2.py
```

### What each example looks like

```json
{
  "category": "REFUND",
  "messages": [
    {"role": "system", "content": "You are a customer support agent... Classify the ticket into exactly one category: ACCOUNT, CANCEL, ... Reply in this format: Category: <CATEGORY> ..."},
    {"role": "user", "content": "Ticket: I need a refund for the broken item"},
    {"role": "assistant", "content": "Category: REFUND\n\nI apologize for the inconvenience. I'll process your refund..."}
  ]
}
```

The model learns: given **only** the ticket, output the category on the first line, then a reply in the trained tone and style. The prompt format lives in one place, `src/formatting.py`, shared by data, training, serving and eval.

> **v1 lesson:** v1 put `Category: REFUND` in the *user* message. The model was handed the answer during training, so it never learned to classify. At eval time the field was blank, and the model just wrote a reply.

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

**Time:** ~1 hour (v2: 1 epoch)

### What happens

```
Base model (Qwen 2.5 3B — knows language, knows nothing about support tickets)
    ↓ Load in 4-bit mode (QLoRA — fits in 16GB T4 GPU)
    ↓ Attach LoRA adapters (small trainable layers, ~1% of parameters)
    ↓ Train on 20,966 examples for 1 epoch, loss only on the assistant reply
    ↓ Check classification accuracy on 200 validation tickets (target ≥ 90%)
    ↓ Monitor loss on W&B (loss goes down = model is learning)
    ↓ Merge adapters into base model
Fine-tuned model (knows how to classify tickets and write support responses)
```

### How to run

1. Go to [kaggle.com](https://www.kaggle.com) → New Notebook → GPU T4
2. Add your secrets: `HF_TOKEN`, `WANDB_API_KEY`
3. Upload `data/processed_v2/` as a Kaggle dataset (or a new version of `fine-tune-data`) and attach it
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
    ↓ Create preference pairs: dataset answer (chosen) vs
    ↓   50% wrong category + same reply, 50% right category + vaguer reply (rejected)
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

In v2, half the rejected answers have the **same reply but a wrong, easily confused category** (ACCOUNT↔SUBSCRIPTION, ORDER↔DELIVERY, REFUND↔INVOICE, ...). This teaches the classification boundary directly. The other half keep the right category with a vaguer reply of similar length, so DPO can't just learn "longer is better".

### Results (v1)

```
Reward accuracy: 1.0    — model always prefers chosen over rejected
Loss: 0.0014            — converged almost immediately
W&B: https://wandb.ai/vsrivastava-dev-srm-institute-of-science-and-technology/huggingface/runs/0f3534qw
```

> **v1 lesson:** a perfect 1.0 straight away means the pairs were too easy. 40% of the rejected answers were a two-sentence generic reply, so the model learned little beyond "be longer". With v2's harder pairs, expect reward accuracy to *climb* toward ~0.9 rather than start at 1.0.

### Output

The aligned model is pushed to HuggingFace Hub: `hadeis/customer-support-qwen25-3b-dpo-v2`
(v1: **[hadeis/customer-support-qwen25-3b-dpo](https://huggingface.co/hadeis/customer-support-qwen25-3b-dpo)**)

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

The GGUFs go to `hadeis/customer-support-qwen25-3b-gguf-v2` under fixed names: `customer-support-3b-v2.Q4_K_M.gguf` (served by default, ~1.9 GB) and `customer-support-3b-v2.Q8_0.gguf`. Setup and eval fall back to Q8_0 if the Q4_K_M export fails.

v1: **[hadeis/customer-support-qwen25-3b-gguf](https://huggingface.co/hadeis/customer-support-qwen25-3b-gguf)**, `Qwen2.5-3B-Instruct.Q8_0.gguf` only (3.06 GB). The v1 Q4_K_M export failed silently. Q8_0 is about 2× slower to serve than the Q4_K_M baseline, which explains part of v1's latency gap.

---

## Stage 5: Serving

**Goal:** Run the model as an API endpoint that accepts tickets and returns responses.

**Runs on:** Your laptop: native Ollama (recommended on Mac, uses the Apple GPU) or Ollama in Docker

**Time:** ~5 minutes setup

### What happens

```
GGUF file on HuggingFace
    ↓ Download to local models/ directory
    ↓ Create model from Modelfile (same system prompt as training)
    ↓ API ready at http://localhost:11434
Any HTTP client can send tickets and get back classifications + responses
```

### Commands

```bash
# Native Ollama (Mac): does everything below, plus pulls the qwen2.5:3b baseline
./setup_mac.sh

# Or with Docker: put the GGUF named in Modelfile's FROM line into models/, then
docker compose up -d
docker exec llm-finetuning-field-notes-ollama-1 ollama create customer-support -f //Modelfile

# Test it:
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"customer-support","messages":[{"role":"user","content":"Ticket: I was charged twice"}]}'
```

### How it works

The `docker-compose.yml` runs the official `ollama/ollama` Docker image and mounts the local `models/` directory into the container. The `Modelfile` tells Ollama which GGUF to load and what system prompt to use.

Ollama provides an **OpenAI-compatible API** — the same `/v1/chat/completions` endpoint that the OpenAI SDK uses. This means any tool that works with the OpenAI API (LangChain, LlamaIndex, custom scripts) works with this model by just changing the base URL to `http://localhost:11434`.

### Performance (v1 model, Q8_0)

| Where | Avg latency per ticket |
|-------|------------------------|
| Docker, CPU only (Windows laptop) | 20.7 s (5.5 tokens/s) |
| Native Ollama, Apple GPU (Mac) | ~3–9 s |
| Ollama on a Kaggle T4 GPU | 3.0 s |

CPU-only inference is slow. With a GPU it's several times faster. For production use at scale, you'd use [vLLM](https://docs.vllm.ai/) with a GPU.

---

## Stage 6: Evaluation

**Goal:** Measure the fine-tuned model against a prompt-engineering baseline and produce a comparison report.

**Runs on:** your laptop (Ollama) **or** a free Kaggle T4 GPU (`notebooks/06_evaluation_kaggle.ipynb`). Both run the same `notebooks/06_evaluation.py` on the same tickets.

**Time:** ~40 min on a Mac (100 tickets × 2 models), ~15 min on Kaggle (+ optional judge)

### What happens

```
100 test tickets (seed 42, sampled from 2,621 held-out tickets)
    ↓
    ├── Fine-tuned model (customer-support)
    │   - Same short system prompt it was trained with (~75 tokens)
    │
    └── Baseline: vanilla qwen2.5:3b, the same base model without fine-tuning
        - Taxonomy + rules + 3 few-shot examples (~420 tokens)
    ↓
Score: strict classification, reply quality (ROUGE-L, optional judge), latency
    ↓
Comparison report (results/comparison_report<tag>.md)
```

### Commands (local)

```bash
./setup_mac.sh            # creates customer-support + pulls qwen2.5:3b
cd notebooks
../.venv/bin/python -I -X utf8 06_evaluation.py

# Options (env vars): SAMPLE_SIZE=500, JUDGE_MODEL=qwen2.5:7b, RESULTS_TAG=_v2,
# FINETUNED_FORMAT=v1 (to evaluate the v1 model with its original prompt)
```

### Commands (Kaggle)

1. Create a Kaggle dataset with `data/processed_v2/test.jsonl`, `notebooks/06_evaluation.py` and `src/formatting.py`
2. New notebook: **File → Import Notebook** → `notebooks/06_evaluation_kaggle.ipynb`
3. Settings: **GPU T4 x1**, **Internet On**, then **Add Data** → your dataset
4. Set `MODEL_VERSION` (`v2` / `v1`) in the first cell, then **Run All**
5. Download `/kaggle/working/proj/results/` from the Output panel

No API keys needed: Ollama runs inside the notebook, serving the fine-tuned model, the baseline and the `qwen2.5:7b` judge on the GPU.

### What it measures

| Metric | What it means |
|--------|--------------|
| **Classification accuracy** | The first line must be `Category: <one of the 11>` and match the label |
| **Invalid format rate** | Responses whose first line isn't a valid `Category:` line |
| **Reply ROUGE-L** | Word overlap with the reference reply: does it match the trained tone and structure? |
| **Judge win rate** | Optional (`JUDGE_MODEL`): a separate model picks the better reply, with A/B order randomized |
| **Latency / tokens** | Speed and verbosity per ticket |

> **v1 lesson:** v1's scorer searched the *whole reply* for any category word. A reply mentioning "account" counted as ACCOUNT, so lucky matches inflated scores. v2 parses only the first line.

### The comparison

Both sides use **the same 3B base model**. The baseline gets the taxonomy, rules and examples in a long prompt. The fine-tuned model gets a short prompt, because the knowledge is in its weights. So any gap measures what fine-tuning adds, not model size.

(The original plan used Qwen 2.5 7B via OpenRouter as the baseline. The evaluation actually ran against the 3B model, locally and on Kaggle. OpenRouter is still supported: set `BASELINE_URL` and `BASELINE_MODEL` plus `OPENROUTER_API_KEY` in `.env`.)

### Output

```
results/evaluation_report<tag>.json      — full metrics
results/comparison_report<tag>.md        — readable comparison table
results/finetuned_predictions<tag>.json  — all fine-tuned model outputs
results/baseline_predictions<tag>.json   — all baseline model outputs
```

---

## Results

### v1: the baseline won (100 test tickets, vs vanilla qwen2.5:3b + few-shot prompt)

| Metric | Baseline (Mac) | Fine-tuned v1 (Mac) | Baseline (Kaggle T4) | Fine-tuned v1 (Kaggle T4) |
|--------|---------------:|--------------------:|---------------------:|--------------------------:|
| Classification accuracy | **77%** | 55% | **73%** | 55% |
| No valid category ("hallucination") | **2%** | 22% | **0%** | 22% |
| Avg latency | 11.9 s (Docker, CPU) | 8.8 s (Apple GPU) | **1.3 s** | 3.0 s |
| Avg tokens/response | 64 | 103 | 66 | 102 |

*Scored with v1's loose scorer (any category word anywhere in the reply). Under v2's strict first-line scorer, v1 scores 0%, because it never outputs a `Category:` line. Latency on the Mac isn't comparable: the two models ran on different hardware.*

### What went wrong in v1

1. **The model was never asked to classify.** The category was in the *input* during training (`Category: X\nTicket: ...`), so it learned to write replies, not to pick categories. The 55% came from replies that happened to mention a category word.
2. **Loss on the prompt.** SFT trained on the system prompt and ticket too, not just the answer.
3. **Prompts didn't match.** Training, the Modelfile (which listed `BILLING`, not a real category) and the eval each used a different system prompt.
4. **DPO pairs were too easy.** Reward accuracy hit 1.0 at once. The model mostly learned "longer is better", not better classification.
5. **Served the bigger Q8_0 file** (the Q4_K_M export failed silently), with longer replies. That made it ~2× slower than the baseline on the same GPU.
6. **Loose scorer.** Any category word anywhere in the reply counted.

What v1 *did* learn: the dataset's tone and structure. Its replies read like the reference answers (on a 5-ticket spot check, a judge preferred them 4–1).

### What changed in v2

| Fix | Where |
|-----|-------|
| Model outputs `Category: X` first; the input is only the ticket | `src/formatting.py`, `src/reformat_v2.py`, `src/data_pipeline.py` |
| One shared system prompt for data, training, Modelfile and eval | `src/formatting.py` (inline copies in the Kaggle notebooks) |
| Loss only on the assistant reply; 1 epoch; val accuracy check | `notebooks/02_sft_training.py` |
| Harder DPO pairs: wrong-category + length-matched degraded replies | `notebooks/03_dpo_training.py` |
| Fixed GGUF names, Q4_K_M served by default (Q8_0 fallback) | `notebooks/04_quantization_kaggle.py`, `setup_mac.sh` |
| Strict first-line scorer, ROUGE-L, optional judge, same-server baseline | `notebooks/06_evaluation.py` |

### v2 (100 test tickets)

| Metric | Baseline (qwen2.5:3b + prompt) | Fine-tuned v2 |
|--------|-------------------------------:|--------------:|
| Classification accuracy | 71.0% | **95.0%** |
| Invalid format rate | **0.0%** | 2.0% |
| Reply ROUGE-L | 0.240 | **0.365** |
| Judge win rate (qwen2.5:7b, single random order) | **53.5%** | 46.5% |
| Avg latency (Kaggle T4) | **0.8 s** | 1.8 s |

Classification was fixed. Replies copied the dataset's padded style (~104 words, stock openers, "contact our support team" deflections), and the single-order judge showed position bias (it picked reply B 61% of the time). Reports: `results/*_kaggle_v2.*`.

### What changed in v3

| Change | Where |
|--------|-------|
| Training replies rewritten to be concise by Qwen 2.5 7B, with placeholder and deflection checks (87% passed; the rest keep the original) | `src/rewrite_v3.py`, `notebooks/01b_rewrite_v3_kaggle.ipynb` |
| DPO gains a third rejected kind: the original padded reply | `notebooks/03_dpo_training.py` |
| Two judges from other model families (Llama 3.1 8B, Gemma 2 9B), each pair judged in both A/B orders, sign test + Wilson CI | `notebooks/06_evaluation.py` |
| 300 test tickets instead of 100 | `notebooks/06_evaluation_kaggle.ipynb` |

### v3 (300 test tickets)

| Metric | Baseline (qwen2.5:3b + prompt) | Fine-tuned v3 |
|--------|-------------------------------:|--------------:|
| Classification accuracy | 72.7% | **91.7%** |
| Invalid format rate | **0.0%** | 7.7% |
| Reply ROUGE-L | 0.205 | **0.442** |
| Judge `llama3.1:8b`: wins / ties | **237** / 49 | 13 / 49 |
| Judge `gemma2:9b`: wins / ties | **153** / 62 | 84 / 62 |
| Avg latency (Kaggle T4) | 0.8 s | **0.6 s** |
| Avg tokens/response | 61 | **38** |

Both judge results are significant (p < 0.001). Judges picked position A 46% / 42% of the time, so position bias is controlled. If a category name anywhere on the first line counted, accuracy would be 99.3%. Reports: `results/*_kaggle_v3_n300.*`.

### What went wrong in v3

1. **The rewrite over-shortened the replies.** The prompt targeted 40–80 words and asked for an opening sentence addressing the issue, but rewrites averaged 35 words (from ~104), and removing stock openers also removed the acknowledgement. The model copied this: 26-word replies vs the baseline's 46. Validation checked placeholders, not length or tone.
2. **DPO saturated.** With the original padded reply as a rejected answer, the pairs were easy: loss ≈ 0.001 and reward accuracy 1.0 by mid-epoch. It reinforced "shorter is better", and most likely loosened the format (`Category: order`, `Category: DEL Delivery`).
3. **ROUGE-L pointed the wrong way.** It rewards overlap with the (short) references, not helpfulness. Only the pairwise judges caught the regression.
4. **The ceiling check was skipped.** `SOURCE = "reference"` in the Kaggle eval notebook scores the cleaned references against the baseline before any training. Running it first would likely have flagged the problem.

**Next (v4):** enforce the length target and an acknowledgement sentence when validating rewrites; run the ceiling check before training; gentler DPO (fewer steps, higher β, curt replies as rejected answers); evaluate the SFT-only model to isolate DPO's effect.

### Serving metrics

```json
{
  "model": "customer-support v1 (Q8_0, 3.06 GB)",
  "runtime": "Ollama in Docker (CPU, Windows laptop)",
  "avg_latency_seconds": 20.72,
  "tokens_per_second": 5.5
}
```

### Training metrics

| Stage | Key metric | Value |
|-------|-----------|-------|
| SFT | Training loss (final) | Converged |
| DPO | Reward accuracy | 1.0 from the start (v1: pairs too easy, see above) |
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
├── setup_mac.sh                        ← Mac setup: venv, GGUF download, Ollama models
│
├── data/
│   ├── processed/                      ← v1 format (category in the input)
│   ├── processed_v2/                   ← v2 format (model outputs the category)
│   │   ├── train.jsonl                 ← 20,966 training examples
│   │   ├── val.jsonl                   ← 2,621 validation examples
│   │   └── test.jsonl                  ← 2,621 test examples
│   └── processed_v3/                   ← v3: rewritten concise replies + original_reply + rewrite_status
│
├── notebooks/
│   ├── 01b_rewrite_v3_kaggle.ipynb     ← Stage 1b: LLM rewrite of training replies (Kaggle T4 ×2)
│   ├── 02_sft_training.py              ← Stage 2: SFT (run on Kaggle)
│   ├── 03_dpo_training.py              ← Stage 3: DPO (run on Kaggle)
│   ├── 04_quantization_kaggle.py       ← Stage 4: Quantization (run on Kaggle)
│   ├── 05_serving.py                   ← Stage 5: Serving setup + throughput test
│   ├── 06_evaluation.py                ← Stage 6: Evaluation + comparison report (local or Kaggle)
│   └── 06_evaluation_kaggle.ipynb      ← Stage 6 on a Kaggle T4 (import this notebook)
│
├── src/
│   ├── data_pipeline.py                ← Stage 1: Data processing script
│   ├── formatting.py                   ← Shared prompt format + strict category parser
│   ├── reformat_v2.py                  ← Convert v1 processed data to v2
│   └── rewrite_v3.py                   ← v2 → v3: concise reply rewrite with validation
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
| **v2** | SFT / DPO / GGUF | `hadeis/customer-support-qwen25-3b-{sft,dpo,gguf}-v2` |
| **SFT v3** | SFT on the rewritten replies | [hadeis/customer-support-qwen25-3b-sft-v3](https://huggingface.co/hadeis/customer-support-qwen25-3b-sft-v3) |
| **DPO v3** | SFT v3 + preference alignment | [hadeis/customer-support-qwen25-3b-dpo-v3](https://huggingface.co/hadeis/customer-support-qwen25-3b-dpo-v3) |
| **GGUF v3** | Q4_K_M (1.9 GB) and Q8_0, the evaluated model | [hadeis/customer-support-qwen25-3b-gguf-v3](https://huggingface.co/hadeis/customer-support-qwen25-3b-gguf-v3) |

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

Unsloth's `save_pretrained_gguf` with `q4_k_m` requires the llama.cpp C++ quantizer under the hood, and it failed silently in v1. Stage 4 now skips a missing Q4_K_M with a warning, and `setup_mac.sh` and the Kaggle eval fall back to Q8_0 automatically. Q4_K_M is worth having: it's about half the size and noticeably faster to serve.

### Unicode/emoji errors on Windows

Run Python with the `-X utf8` flag: `python -I -X utf8 script.py`. The scripts use emoji in print statements which Windows' default cp1252 encoding can't handle.

---

## Cost Summary

| Resource | Provider | Cost |
|----------|----------|------|
| Data processing | Laptop CPU | **$0** |
| SFT training (~1 hr on T4) | Kaggle free tier | **$0** |
| DPO training (~1 hr on T4) | Kaggle free tier | **$0** |
| Quantization (~10 min on T4) | Kaggle free tier | **$0** |
| Model storage | HuggingFace Hub | **$0** |
| Experiment tracking | W&B free tier | **$0** |
| Serving | Ollama on laptop (native or Docker) | **$0** |
| Evaluation | Laptop, or Kaggle free tier | **$0** |
| **Total** | | **$0** |

---

## License

The base model (Qwen 2.5) is released under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The training dataset (Bitext) has its own license on HuggingFace. The pipeline code in this repository is for educational purposes.
