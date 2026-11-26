# Fine-Tuning Pipeline — Walkthrough

A step-by-step guide to building an end-to-end LLM fine-tuning pipeline for customer support ticket classification and response generation. Each stage builds on the previous one. No steps are skipped.

---

## What This Project Does

```
Customer submits a support ticket
        ↓
Model classifies it into a category (ACCOUNT, ORDER, REFUND, etc.)
        ↓
Model drafts a response in the company's tone and format
```

The goal: prove that a small fine-tuned model (7B parameters) outperforms a large generic model (GPT-4o) on this specific task — with measured numbers.

---

## The Pipeline at a Glance

```
 STAGE 1        STAGE 2       STAGE 3       STAGE 4       STAGE 5       STAGE 6
┌────────┐    ┌────────┐    ┌────────┐    ┌────────┐    ┌────────┐    ┌────────┐
│  DATA  │───▶│  SFT   │───▶│  DPO   │───▶│QUANTIZE│───▶│ SERVE  │───▶│  EVAL  │
│        │    │        │    │        │    │        │    │        │    │        │
│ Clean  │    │ Teach  │    │ Align  │    │Compress│    │ Deploy │    │Measure │
│the data│    │the model│   │to human│    │the     │    │as API  │    │before  │
│        │    │        │    │prefs   │    │model   │    │        │    │vs after│
└────────┘    └────────┘    └────────┘    └────────┘    └────────┘    └────────┘
  Laptop       Kaggle GPU    Kaggle GPU    Laptop        Laptop        Kaggle GPU
  ~30 min      ~2-3 hrs      ~1 hr         ~30 min       ~5 min        ~1 hr
```

---

## Stage 1: Data Processing ✅ COMPLETE

**What:** Take a raw customer support dataset and make it clean, safe, and formatted for training.

**Where it runs:** Laptop (no GPU needed)

**Plain English:** Before teaching the model, the training data needs to be cleaned — just like cleaning ingredients before cooking. Dirty data = bad model.

### What happens step by step

```
Step 1 — Load Dataset
  Download 26,872 customer support tickets from HuggingFace Hub.
  Each ticket has: customer message, agent response, category.

Step 2 — Remove Duplicates (Dedup)
  Exact duplicates:  Identical tickets → removed (0 found)
  Near duplicates:   Paraphrased tickets saying the same thing → removed (664 found)

  Example of a near duplicate:
    "I want to cancel my subscription immediately"
    "I'd like to cancel my subscription right away"
    ↑ Same meaning, different words. Model learns nothing new from both. Remove one.

Step 3 — Scrub Personal Information (PII)
  "Contact John Smith at john@gmail.com"
        ↓ becomes
  "Contact <PERSON> at <EMAIL_ADDRESS>"

  Why: If the model memorizes real names/emails, it can leak them later.
  This is a legal requirement in production systems.

Step 4 — Quality Filter
  Remove tickets that are:
  - Too short (< 10 words) — not enough to learn from
  - Too long (> 2048 words) — exceeds model's memory
  - Empty responses — useless as training data

Step 5 — Format for Training
  Convert raw text into the chat format the model expects:

  Before: { instruction: "cancel my order", response: "Sure, I'll help..." }

  After:  { messages: [
              { role: "system",    content: "A customer support agent..." },
              { role: "user",      content: "Category: ORDER\nTicket: cancel my order" },
              { role: "assistant", content: "Sure, I'll help..." }
            ]}

  Why: LLMs need specific role markers (system/user/assistant) to know
  who is speaking. Wrong format = garbage output.

Step 6 — Split into Train / Validation / Test
  Train: 20,966 (80%) — model learns from these
  Val:    2,621 (10%) — checks for overfitting during training
  Test:   2,621 (10%) — final exam, used once at the end
```

### Output

```
data/processed/train.jsonl  — 20,966 examples (20 MB)
data/processed/val.jsonl    —  2,621 examples (2.6 MB)
data/processed/test.jsonl   —  2,621 examples (2.6 MB)
```

### How to run

```bash
python -I -X utf8 src/data_pipeline.py
```

### Key terms learned

| Term | Meaning |
|------|---------|
| **Dedup** | Removing duplicate/similar entries so the model doesn't memorize repeats |
| **PII** | Personally Identifiable Information — names, emails, phone numbers |
| **Chat template** | The specific format (system/user/assistant roles) that LLMs expect |
| **Train/Val/Test split** | Train = learn, Val = monitor, Test = final exam |
| **Stratified split** | Each split has the same proportion of categories |

---

## Stage 2: Supervised Fine-Tuning (SFT) ✅ COMPLETE

**What:** Teach the base model to classify tickets and write responses in the right format and tone.

**Where it runs:** Kaggle Notebook (free T4 GPU)

**Plain English:** The base model (Qwen 2.5 7B) is a general-purpose AI that knows many things but nothing about this specific support task. SFT shows it thousands of examples of "here's a ticket → here's the correct response" until it learns the pattern.

### What happens step by step

```
Step 1 — Load the base model
  Download Qwen 2.5 7B from HuggingFace.
  Load it in 4-bit mode (QLoRA) so it fits in the free T4 GPU's 16GB memory.
  The full model would need ~28GB — 4-bit compression makes it ~6GB.

Step 2 — Attach LoRA adapters
  Instead of changing all 7 billion parameters (expensive, slow), LoRA adds
  small trainable "adapter" layers on top of the frozen model.
  Only ~1% of parameters get trained. The rest stay frozen.

  Think of it like this:
    Full fine-tuning = rewriting the entire textbook
    LoRA            = adding sticky notes to specific pages

Step 3 — Train
  Feed the 20,966 training examples through the model.
  For each example:
    1. Model reads the ticket
    2. Model generates a response
    3. Compare to the correct response
    4. Adjust the LoRA adapter weights to reduce the error
  Repeat for 2-3 passes (epochs) over the full dataset.

  Monitor on W&B dashboard:
    - Loss going down = model is learning
    - Loss plateauing = model has learned what it can
    - Loss going up on val set = overfitting, stop training

Step 4 — Save the trained model
  Merge the LoRA adapters back into the base model.
  Upload to HuggingFace Hub (private repo).
```

### Key terms to know

| Term | Meaning |
|------|---------|
| **SFT** | Supervised Fine-Tuning — training on input-output pairs |
| **Base model** | The pre-trained LLM before any fine-tuning (Qwen 2.5 7B) |
| **QLoRA** | 4-bit quantized LoRA — fits large models on small GPUs |
| **LoRA** | Low-Rank Adaptation — trains a small adapter instead of the whole model |
| **Rank (r)** | Size of the LoRA adapter. Higher = more capacity but more memory |
| **Epoch** | One full pass through the entire training dataset |
| **Loss** | How wrong the model's predictions are. Lower = better |
| **Overfitting** | Model memorizes training data instead of learning patterns. Performs well on training data, poorly on new data |
| **Inference** | Using the trained model to get predictions on new inputs |

### What to read before this stage

1. **AI Eng from Scratch — Phase 10, Lesson 6:** Instruction Tuning — SFT
2. **AI Eng from Scratch — Phase 11, Lesson 8:** Fine-Tuning with LoRA & QLoRA
3. **Unsloth Qwen 2.5 Notebook** — the actual code starting point

---

## Stage 3: Preference Alignment (DPO) ✅ COMPLETE

**What:** Teach the model to prefer high-quality responses over mediocre ones.

**Where it runs:** Kaggle Notebook (same session as Stage 2)

**Plain English:** SFT teaches the model *what* to say. DPO teaches it *how to say it better*. Given two possible responses to the same ticket, DPO trains the model to prefer the one humans rated higher.

### What happens step by step

```
Step 1 — Create preference pairs
  For each ticket, create two responses:
    "chosen"  = the human-approved good response
    "rejected" = a lower-quality response (generated by the SFT model, or degraded)

  Example:
    Ticket: "I was charged twice for my order"

    Chosen:   "That's concerning — a duplicate charge should not have occurred.
               Initiating a refund for the extra charge now. It will reflect
               in 3-5 business days. Reference: #RF-2024-8832."

    Rejected: "Sorry about that! I can help with billing issues.
               Please contact our billing team for assistance."

    ↑ The chosen response is specific, actionable, and professional.
      The rejected response is vague and passes the buck.

Step 2 — Train with DPO
  For each preference pair:
    1. Model scores both responses
    2. Adjust weights to increase the score of "chosen"
       and decrease the score of "rejected"
  One epoch is usually enough.

Step 3 — Save the aligned model
  Merge the DPO adapter into the SFT model.
  Upload to HuggingFace Hub.
```

### Key terms to know

| Term | Meaning |
|------|---------|
| **DPO** | Direct Preference Optimization — learns from chosen/rejected pairs |
| **RLHF** | The older method DPO replaced — needed a separate reward model, more complex |
| **Preference pair** | A (chosen, rejected) pair for the same input |
| **Beta (β)** | Controls how much the model can drift from SFT. Low = strong preference learning, high = stays close to SFT |
| **Alignment** | Making the model's outputs match human preferences and values |

### What to read before this stage

1. **AI Eng from Scratch — Phase 10, Lesson 7:** RLHF — Reward Model + PPO
2. **AI Eng from Scratch — Phase 10, Lesson 8:** DPO — Direct Preference Optimization
3. **HuggingFace Blog — Fine-tune Llama 2 with DPO**

---

## Stage 4: Quantization ✅ COMPLETE

**What:** Compress the trained model from 16-bit to 4-bit so it's small and fast enough to serve.

**Where it runs:** Laptop (CPU, no GPU needed)

**Plain English:** The trained model is ~14GB in full precision. Quantization shrinks it to ~4.5GB by reducing the precision of each number from 16-bit to 4-bit — like rounding 3.14159265 to 3.14. The model gets 4x smaller with minimal quality loss.

### What happens step by step

```
Step 1 — Convert model format
  Convert from HuggingFace format → GGUF format (used by llama.cpp).
  GGUF is a universal format that runs on any CPU or GPU.

Step 2 — Quantize to 4-bit
  Apply Q4_K_M quantization (best balance of size vs quality).

  Before: each weight is a 16-bit number (2 bytes)  → model = ~14GB
  After:  each weight is a 4-bit number (0.5 bytes)  → model = ~4.5GB

Step 3 — Validate
  Run 50 test tickets through both the original and quantized model.
  Compare outputs. If >95% match → quantization is safe.
```

### Key terms to know

| Term | Meaning |
|------|---------|
| **Quantization** | Reducing the precision of model weights to make it smaller/faster |
| **GGUF** | A file format for quantized models, used by llama.cpp |
| **Q4_K_M** | A specific quantization method — 4-bit with smart rounding |
| **INT4 / INT8** | 4-bit / 8-bit integer precision (vs 16-bit or 32-bit float) |
| **Perplexity** | Measures how much quality was lost after quantization. Lower = better |

### What to read before this stage

1. **AI Eng from Scratch — Phase 10, Lesson 11:** Quantization: INT8, GPTQ, AWQ, GGUF
2. **Maxime Labonne — Introduction to Weight Quantization** (visual blog post)

---

## Stage 5: Serving ✅ COMPLETE

**What:** Run the quantized model as an API that accepts tickets and returns responses.

**Where it runs:** Laptop (CPU) or free HuggingFace Space

**Plain English:** The model is a file sitting on disk. Serving turns it into a running API — send it a ticket via HTTP, get back a classification and response. Same interface as calling the OpenAI API, but it runs locally.

### What happens step by step

```
Step 1 — Start the server
  One command:
    python -m llama_cpp.server --model ./model-Q4_K_M.gguf --port 8000

  This starts an OpenAI-compatible API at http://localhost:8000

Step 2 — Test it
  Send a ticket:
    curl http://localhost:8000/v1/chat/completions \
      -d '{"messages": [{"role": "user", "content": "I was charged twice"}]}'

  Get back:
    {"choices": [{"message": {"content": "Category: BILLING\nI see a duplicate charge..."}}]}

Step 3 — Measure throughput
  Run 100 test tickets and record:
    - Tokens per second
    - Time to first token
    - Total cost per 1,000 tickets
```

### Key terms to know

| Term | Meaning |
|------|---------|
| **Serving** | Running a model as a live API that accepts requests |
| **Endpoint** | The URL where the API listens (e.g., `/v1/chat/completions`) |
| **Throughput** | How many tokens the model generates per second |
| **Latency** | How long it takes to get a response |
| **Tokens/sec** | The speed metric — higher = faster |

### What to read before this stage

1. **AI Eng from Scratch — Phase 10, Lesson 12:** Inference Optimization
2. **AI Eng from Scratch — Phase 7, Lesson 12:** KV Cache, Flash Attention
3. **llama-cpp-python Server Docs**

---

## Stage 6: Evaluation ✅ COMPLETE

**What:** Compare the fine-tuned model against a prompt-engineering baseline and publish the results.

**Where it runs:** Kaggle GPU (for model eval) + Laptop (for report)

**Plain English:** This is the punchline of the project. Run the same test tickets through both the generic model (with a system prompt) and the fine-tuned model. Measure which one is more accurate, faster, and cheaper. The numbers tell the story.

### What happens step by step

```
Step 1 — Set up the prompt-engineering baseline
  Take GPT-4o (or a free API) and give it:
    - A 4,000-token system prompt with all the rules
    - 5 few-shot examples
  Run all 2,621 test tickets through it.

Step 2 — Run the fine-tuned model
  Run the same 2,621 test tickets through the fine-tuned quantized model.

Step 3 — Compare metrics

  | Metric                  | Prompting Baseline | Fine-Tuned Model |
  |-------------------------|--------------------|------------------|
  | Classification accuracy | ~78%               | target >90%      |
  | Usable response drafts  | ~60%               | target >80%      |
  | Category hallucination  | ~12%               | target <2%       |
  | Cost per 1K tickets     | ~$12-17            | ~$0.04-0.08      |

Step 4 — Write model card
  Document everything: what data was used, how the model was trained,
  what it's good/bad at, intended use, limitations.

Step 5 — Publish
  Upload model + model card to HuggingFace Hub.
  Write the LinkedIn post with the before/after numbers.
```

### Key terms to know

| Term | Meaning |
|------|---------|
| **Baseline** | The "before" measurement — what the system does without fine-tuning |
| **ROUGE-L** | Measures word overlap between generated and reference text |
| **BERTScore** | Measures semantic similarity (meaning, not exact words) |
| **LLM-as-Judge** | Using another LLM to rate response quality on a 1-5 scale |
| **Model card** | A standardized document describing a model's training, capabilities, and limitations |
| **Hallucination rate** | How often the model outputs categories that don't exist in the taxonomy |

### What to read before this stage

1. **AI Eng from Scratch — Phase 10, Lesson 10:** Evaluation — Benchmarks, Evals
2. **AI Eng from Scratch — Phase 11, Lesson 10:** Evaluation & Testing
3. **HuggingFace Open LLM Leaderboard — About tab**

---

## Project Structure

```
llm-finetuning-field-notes/
├── plan.md              ← Detailed technical plan with citations
├── WALKTHROUGH.md       ← This file (beginner-friendly guide)
├── data/
│   ├── raw/             ← Original dataset snapshot
│   └── processed/       ← Clean train/val/test splits
├── notebooks/           ← Kaggle/Colab notebooks (Stages 2-3, 6)
├── src/
│   └── data_pipeline.py ← Stage 1 script
└── results/             ← Evaluation metrics and comparison report
```

---

## Glossary

Quick reference for every term used across all stages:

| Term | Meaning |
|------|---------|
| **Base model** | Pre-trained LLM before fine-tuning |
| **Fine-tuning** | Training a model further on domain-specific data |
| **SFT** | Supervised Fine-Tuning — learning from input→output pairs |
| **DPO** | Direct Preference Optimization — learning from chosen/rejected pairs |
| **LoRA** | Low-Rank Adaptation — small trainable adapter, 1% of model parameters |
| **QLoRA** | LoRA + 4-bit quantization — fits big models on small GPUs |
| **Quantization** | Compressing model weights (16-bit → 4-bit) |
| **GGUF** | Universal quantized model format |
| **Inference** | Using the model to get predictions on new inputs |
| **Serving** | Running the model as a live API |
| **Epoch** | One full pass through the training data |
| **Loss** | How wrong the model is — lower is better |
| **Overfitting** | Memorizing training data instead of learning patterns |
| **Dedup** | Removing duplicate/similar entries from data |
| **PII** | Personally Identifiable Information (names, emails, etc.) |
| **Chat template** | The role-based format (system/user/assistant) LLMs expect |
| **Tokenizer** | Converts text to numbers (tokens) the model can process |
| **Throughput** | Speed — tokens generated per second |
| **Latency** | Time to get a response |
| **Baseline** | The "before" measurement to compare against |
| **Model card** | Documentation of how a model was built and what it can do |
