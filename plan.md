# LLM Fine-Tuning Field Notes: Customer Support Ticket Classification & Response Generation

## Table of Contents

- [Problem Statement](#problem-statement)
- [Industry Context: Why This Matters Now](#industry-context-why-this-matters-now)
- [Why Prompt Engineering Fails at Scale](#why-prompt-engineering-fails-at-scale)
- [Why Fine-Tuning Is the Answer](#why-fine-tuning-is-the-answer)
- [Architecture](#architecture)
- [Pipeline Stages](#pipeline-stages)
- [Tech Stack](#tech-stack)
- [Prerequisites & Setup](#prerequisites--setup)
- [Evaluation & Success Metrics](#evaluation--success-metrics)
- [Cost Analysis](#cost-analysis)
- [References & Citations](#references--citations)

---

## Problem Statement

**Customer support at scale is broken.** SaaS companies handling 5,000–50,000 tickets per month face a hard ceiling: generic LLMs with prompt engineering achieve ~72–78% ticket routing accuracy and produce usable response drafts only ~55–60% of the time. The remaining 40%+ requires human rework — costing more in agent labor than the LLM API itself.

The root cause is not the model's intelligence. It is the **mismatch between a general-purpose model and a domain-specific task** that demands:

- A fixed taxonomy of 30–100+ ticket categories (not open-ended generation)
- Company-specific tone, format, and policy rules
- Consistent structured output that feeds downstream automation
- A learning loop where human corrections improve future performance

Prompt engineering addresses none of these structurally. Fine-tuning does.

**This project builds a reproducible, single-command pipeline that takes raw customer support data → cleans it → fine-tunes an 8B LLM via QLoRA → aligns it with human preferences via DPO → quantizes it → serves it → evaluates it against a prompt-engineering baseline — and publishes the before/after metrics.**

---

## Industry Context: Why This Matters Now

### The scale of the problem

- **31% of enterprises** have deployed support chatbots — the **2nd highest GenAI adoption** after code copilots [1]
- **$500M+ annual spend** on GenAI in healthcare alone, with customer service ranking in the **top 3 functions** for GenAI investment across all industries [2]
- **62% of leaders** cite talent shortage as the top barrier to scaling GenAI — companies are actively hiring engineers who can build these pipelines [2]
- **90% of enterprise leaders** are either waiting or running small-scale pilots — few have production-grade pipelines [2]

### What leading companies have demonstrated

| Company | What happened | Scale | Source |
|---------|--------------|-------|--------|
| **Klarna** | AI assistant handles ⅔ of all customer service chats | 2.3M conversations/month, 23 markets, 35 languages | [3] |
| **Klarna** | Equivalent of 700 full-time agents replaced | Resolution time: 11 min → 2 min | [3] |
| **Klarna** | Projected profit improvement | **$40M USD annually** | [3] |
| **Unity** | AI deflected support tickets and saved costs | 8,000 tickets deflected, **$1.3M saved** | [4] |
| **Replit** | Fine-tuned 3B model outperformed CodeLlama 7B | 2x smaller model, better benchmark scores | [5] |
| **Cosine** | Fine-tuned GPT-4o for bug detection (Genie) | SWE-bench: 19.27% → **30.08%** | [6] |
| **Distyl** | Fine-tuned GPT-4o for text-to-SQL | **#1 on BIRD-SQL** benchmark (71.83%) | [6] |

---

## Why Prompt Engineering Fails at Scale

Each failure mode below is documented in public engineering disclosures. This is not theoretical — these are measured production failures.

### 1. Context Window Saturation

**The problem:** Domain-specific rules, taxonomy lists, tone guidelines, and few-shot examples consume thousands of tokens in the system prompt. At 8,000 tickets/month, the same 4,000-token instruction set is re-sent with every API call — 32M tokens/month wasted on redundant instructions.

**Industry evidence:** Honeycomb's Query Assistant faced schemas with **5,000+ fields** that could not fit in any context window. The workaround — constraining to fields active in the past 7 days — was described as "imperfect" and still broke for large customers [7].

> *"We constrain a schema to only include fields that received data in the past seven days."* — Honeycomb Engineering [7]

### 2. Compounding Error in Chained Calls

**The problem:** Complex tickets require multi-step reasoning (classify → extract entities → check policy → draft response). Each LLM call in the chain has independent accuracy. Chaining 5 calls at 90% accuracy each yields **59% end-to-end accuracy** (0.9⁵ = 0.59).

**Industry evidence:** Honeycomb explicitly measured this degradation and concluded that LangChain-style sequential chaining **"won't solve all your life's problems"** due to mathematical accuracy decay [7].

> *"A 90% accurate process repeated five times drops to roughly 59% accuracy."* — Honeycomb Engineering [7]

### 3. Format Hallucination

**The problem:** Generic LLMs generate plausible-sounding but invalid outputs — inventing ticket categories outside the taxonomy, producing inconsistent JSON structures, or adding preamble text that breaks downstream parsers.

**Industry evidence:** Cosine built "Genie" specifically because generic models could not reliably output in the **exact code patch format** required. Fine-tuning GPT-4o produced the **largest single improvement on SWE-bench** (19.27% → 30.08%) — the gain came from format compliance, not intelligence [6].

> *"The fine-tuned model learned to output in specific formats like code patches."* — OpenAI GPT-4o Fine-Tuning Case Study [6]

### 4. Style and Tone Drift

**The problem:** System prompts enforce a brand voice at the start of a conversation, but models revert to generic "helpful assistant" tone after a few turns. At scale, this creates inconsistent customer experience across thousands of interactions.

**Industry evidence:** Anyscale's research established the foundational insight: **fine-tuning teaches form and style; prompting teaches facts.** A model fine-tuned on Shakespeare's writing style for $7 successfully mimicked the voice — but prompting the same style instruction was unreliable and inconsistent [8].

> *"Fine-tuning typically results in creating a niche model for a niche use-case...usually those that involve learning the style or form of language."* — Anyscale [8]

### 5. No Learning Loop

**The problem:** When a support lead corrects a misrouted ticket or rewrites a bad draft, that correction is lost. The next identical ticket produces the same wrong output. Prompt engineering has no mechanism to incorporate feedback at scale.

**Industry evidence:** Klarna's $40M savings came not from a static system but from a continuously improving one. Generic API-based approaches cannot replicate this — corrections must feed back into the model [3].

### 6. Cost Scaling

**The problem:** System prompt tokens are billed on every call. A 4,000-token system prompt × 8,000 tickets/month = 32M tokens/month spent re-reading the same instructions. Few-shot examples add another 2,000+ tokens per call.

**Measured comparison:**

```
GPT-4o with system prompt:    ~$2.50/1M input tokens × (4K system + 800 ticket) = $12/1K tickets
GPT-4o with few-shot + CoT:   ~$2.50/1M input tokens × (6K system + 800 ticket) = $17/1K tickets
Fine-tuned 8B self-hosted:    ~$0.05–0.10/1M tokens × (800 ticket only)          = $0.04–0.08/1K tickets
```

**At 8,000 tickets/month:** $96–136/month (prompting) vs. $0.32–0.64/month (fine-tuned, self-hosted).

---

## Why Fine-Tuning Is the Answer

### The core insight

> *"Fine-tuning is for form, not facts."* — Anyscale [8]

Customer support ticket handling is **primarily a form problem:**

- The taxonomy is fixed → the model needs to output only valid categories (form)
- The tone is brand-specific → the model needs to write in a consistent voice (form)
- The response structure is templated → JSON/markdown with specific fields (form)
- The escalation rules are pattern-based → learned from thousands of examples (form)

This is exactly what fine-tuning excels at. The factual knowledge (product docs, pricing, policies) can be injected via RAG at inference time — fine-tuning handles everything else.

### What fine-tuning solves structurally

| Prompting failure | Fine-tuning solution |
|-------------------|---------------------|
| 4,000-token system prompt on every call | Form is in the weights — zero system prompt overhead |
| Format hallucination (invalid categories) | Constrained output vocabulary — only seen categories can be generated |
| Tone drift after few turns | Style learned from thousands of examples — consistent across all turns |
| No learning loop | Monthly retrain on corrected data — model improves over time |
| Chained call error compounding | Single forward pass handles classification + response — no chain |
| $136/month at 8K tickets | $0.64/month self-hosted (quantized, on free-tier GPU) |

### Why a small fine-tuned model beats a large generic one

Replit demonstrated that a **fine-tuned 3B model outperforms CodeLlama 7B** (2.3x larger) on domain-specific benchmarks [5]. Distyl's fine-tuned GPT-4o reached **#1 on BIRD-SQL** — not because fine-tuning made it smarter, but because it learned the exact output format and self-correction patterns the task required [6].

**A 7B–8B model fine-tuned on 10K–50K domain examples will outperform GPT-4o with the best prompt engineering on a narrow, well-defined task.** This is not a hypothesis — it is a repeatedly measured result.

#### 📚 Foundational Reads — Before Starting

Read these before writing any code. They build the mental model for why this pipeline exists.

**🎓 AI Engineering from Scratch — Prerequisites (do these lessons first):**

| Lesson | Why Before Starting |
|--------|-------------------|
| **Phase 7, Lesson 2:** Self-Attention from Scratch | Cannot understand fine-tuning without knowing what the model actually computes — this builds attention from first principles |
| **Phase 7, Lesson 3:** Multi-Head Attention | LoRA targets attention projection matrices (q_proj, k_proj, v_proj) — need to know what these are before configuring LoRA |
| **Phase 3, Lesson 5:** Loss Functions: MSE, Cross-Entropy, Contrastive | The entire training loop optimizes cross-entropy loss — need to understand what it measures and why it goes down |
| **Phase 3, Lesson 6:** Optimizers: SGD, Momentum, Adam, AdamW | Stage 2 uses AdamW with specific learning rates and warmup — need to know what these knobs do |

**📖 Blog reads (skim before starting, re-read as needed):**

| # | Resource | Why Read This → What It Teaches |
|---|----------|---------------------------------|
| 1 | [Anyscale — Fine-Tuning Is for Form, Not Facts](https://www.anyscale.com/blog/fine-tuning-is-for-form-not-facts) | The single most important mental model for this project → teaches the exact boundary: fine-tune for style/format/tone, use RAG for facts |
| 2 | [Honeycomb — The Hard Stuff Nobody Talks About LLM](https://honeycomb.io/blog/hard-stuff-nobody-talks-about-llm) | First-hand account of building an LLM product → teaches what actually breaks in production: context window limits, chaining errors |
| 3 | [Klarna Press Release — AI Assistant](https://www.klarna.com/international/press/klarna-ai-assistant-handles-two-thirds-of-customer-service-chats-in-its-first-month/) | The headline case study → teaches what $40M in savings looks like, the scale (2.3M conversations) |
| 4 | [OpenAI — GPT-4o Fine-Tuning](https://openai.com/index/gpt-4o-fine-tuning/) | Cosine and Distyl case studies → teaches what measurable improvements look like |
| 5 | [HuggingFace NLP Course — Ch.1](https://huggingface.co/learn/nlp-course/chapter1/1) | Free course intro → teaches the Transformers library, pipeline API, tokenizers, model hub |
| 6 | [Sebastian Raschka — Understanding Large Language Models](https://magazine.sebastianraschka.com/p/understanding-large-language-models) | Best plain-English overview → teaches attention, pre-training vs fine-tuning, LoRA, RLHF in one post |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     END-TO-END FINE-TUNING PIPELINE                        │
│                  Customer Support Ticket Classification                     │
│                       & Response Generation                                │
└─────────────────────────────────────────────────────────────────────────────┘

   ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
   │  STAGE 1 │───▶│  STAGE 2 │───▶│  STAGE 3 │───▶│  STAGE 4 │───▶│  STAGE 5 │───▶│  STAGE 6 │
   │   DATA   │    │   SFT    │    │   DPO    │    │ QUANTIZE │    │  SERVE   │    │   EVAL   │
   └────┬─────┘    └────┬─────┘    └────┬─────┘    └────┬─────┘    └────┬─────┘    └────┬─────┘
        │               │               │               │               │               │
        ▼               ▼               ▼               ▼               ▼               ▼
  ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐
  │• Dedup    │  │• QLoRA    │  │• Preference│  │• GGUF     │  │• vLLM /   │  │• Accuracy │
  │• PII scrub│  │• Unsloth  │  │  pairs     │  │• GPTQ     │  │  llama.cpp│  │• Latency  │
  │• Quality  │  │• Chat     │  │• TRL       │  │• AWQ      │  │• API      │  │• Cost/1M  │
  │  filter   │  │  template │  │  DPOTrainer│  │           │  │  endpoint │  │  tokens   │
  │• Split    │  │• W&B      │  │• Beta      │  │           │  │           │  │• Safety   │
  │  train/val│  │  logging  │  │  tuning    │  │           │  │           │  │• Model    │
  └───────────┘  └───────────┘  └───────────┘  └───────────┘  └───────────┘  │  card     │
                                                                              └───────────┘
        │               │               │               │               │               │
        ▼               ▼               ▼               ▼               ▼               ▼
  ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐
  │ Output:   │  │ Output:   │  │ Output:   │  │ Output:   │  │ Output:   │  │ Output:   │
  │ Clean     │  │ LoRA      │  │ DPO-      │  │ INT4      │  │ HTTP      │  │ Report +  │
  │ JSONL     │  │ adapter   │  │ aligned   │  │ model     │  │ endpoint  │  │ model card│
  │ dataset   │  │ + merged  │  │ adapter   │  │ file      │  │ /v1/chat  │  │ before vs │
  │           │  │ model     │  │           │  │           │  │           │  │ after     │
  └───────────┘  └───────────┘  └───────────┘  └───────────┘  └───────────┘  └───────────┘

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │                          BASELINE COMPARISON                               │
  │                                                                            │
  │  ┌─────────────────────┐         vs.        ┌──────────────────────┐       │
  │  │  PROMPTING BASELINE │                     │  FINE-TUNED MODEL   │       │
  │  │                     │                     │                     │       │
  │  │  GPT-4o / Qwen API  │                     │  Qwen 2.5 7B QLoRA │       │
  │  │  + system prompt    │                     │  + DPO alignment    │       │
  │  │  + few-shot (5)     │                     │  + INT4 quantized   │       │
  │  │                     │                     │                     │       │
  │  │  Accuracy: ~78%     │                     │  Accuracy: >90%     │       │
  │  │  Usable drafts: ~60%│                     │  Usable drafts: >80%│       │
  │  │  Cost: ~$136/mo     │                     │  Cost: ~$1/mo       │       │
  │  └─────────────────────┘                     └──────────────────────┘       │
  └─────────────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────────────┐
  │                         INFRASTRUCTURE                                     │
  │                                                                            │
  │  Training:  Kaggle T4 (free) or Colab (free) via Unsloth                   │
  │  Storage:   HuggingFace Hub (free, private repos)                          │
  │  Serving:   llama-cpp-python (local) or HF Spaces (free)                   │
  │  Tracking:  Weights & Biases (free tier)                                   │
  │  Eval:      lm-evaluation-harness (open source)                            │
  └─────────────────────────────────────────────────────────────────────────────┘
```

---

## Pipeline Stages

### Stage 1: Data Processing

**Objective:** Transform raw customer support data into clean, deduplicated, PII-free training examples in chat format.

**Input:** Raw dataset (Bitext Customer Support Dataset or equivalent)
**Output:** `train.jsonl`, `val.jsonl`, `test.jsonl` in chat-template format

**Steps:**

1. **Load dataset** from HuggingFace Hub
   - Primary: `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (26K examples, 27 categories)
   - Alternative: Generate synthetic data using a free LLM API for custom taxonomy
   
2. **Deduplication**
   - Exact dedup via hash comparison
   - Near-dedup via MinHash + LSH (using `datasketch` library)
   - Target: <1% duplicate rate
   
3. **PII Scrubbing**
   - Run `presidio-analyzer` + `presidio-anonymizer` over all text fields
   - Detect: emails, phone numbers, names, addresses, credit card numbers
   - Replace with typed placeholders: `[EMAIL]`, `[PHONE]`, `[NAME]`
   
4. **Quality Filtering**
   - Remove examples with <10 tokens (too short to learn from)
   - Remove examples with >2048 tokens (exceeds training context)
   - Remove examples where response is generic/boilerplate
   
5. **Format Conversion**
   - Convert to chat template format matching target model (Qwen 2.5 / Llama 3.1)
   - Structure: `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`
   
6. **Train/Val/Test Split**
   - 80% train, 10% validation, 10% test
   - Stratified by category to ensure representation

**Tools:** Python, `datasets`, `datasketch`, `presidio-analyzer`, `presidio-anonymizer`
**Runs on:** Laptop (CPU only, no GPU required)

#### 📚 Learn While Building — Stage 1

**🎓 AI Engineering from Scratch — Do these before Stage 1:**

| Lesson | Why Before This Stage |
|--------|----------------------|
| **Phase 10, Lesson 1:** Tokenizers: BPE, WordPiece, SentencePiece | Data goes through the tokenizer before training — need to understand what tokens are, why sequence length matters, why the same text produces different tokens per model |
| **Phase 10, Lesson 2:** Building a Tokenizer from Scratch | Hands-on understanding of how text becomes numbers — explains why PII scrubbing must happen before tokenization and why chat template tokens are special |

**📖 Practical resources:**

| # | Resource | Why Read This → What It Teaches |
|---|----------|---------------------------------|
| 1 | [Datasets Quickstart](https://huggingface.co/docs/datasets/quickstart) | The whole pipeline runs through this library → teaches `load_dataset`, `map()`, `filter()`, `push_to_hub()` in 15 min |
| 2 | [FineWeb Blog Post](https://huggingface.co/spaces/HuggingFace/blogpost-fineweb-v1) | How HuggingFace actually cleaned their flagship dataset → shows dedup, quality filtering, and scoring at scale with visuals |
| 3 | [Presidio Quickstart](https://microsoft.github.io/presidio/getting_started/) | The PII engine used in Step 3 → shows how to detect and anonymize emails, names, card numbers in 10 lines of code |
| 4 | [Chat Templates Guide](https://huggingface.co/docs/transformers/chat_templating) | Wrong chat template = garbage model → explains `<|im_start|>` tokens, model-specific formats, how to verify correctness |

---

### Stage 2: Supervised Fine-Tuning (SFT)

**Objective:** Train the base model to classify tickets and generate responses in the target format and tone.

**Input:** `train.jsonl`, `val.jsonl` from Stage 1
**Output:** LoRA adapter weights + merged full model

**Steps:**

1. **Load base model in 4-bit quantized mode**
   ```
   Model: unsloth/Qwen2.5-7B (or unsloth/Meta-Llama-3.1-8B)
   Loading: 4-bit quantization via bitsandbytes
   VRAM required: ~6GB (fits T4 16GB)
   ```

2. **Configure LoRA**
   ```
   r (rank): 16
   lora_alpha: 16
   target_modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
   dropout: 0.05
   ```

3. **Training configuration**
   ```
   Epochs: 2–3
   Learning rate: 2e-4
   Batch size: 4 (with gradient accumulation = 4, effective batch = 16)
   Max sequence length: 2048
   Optimizer: adamw_8bit
   Scheduler: cosine
   Warmup ratio: 0.03
   ```

4. **Training execution**
   - Use Unsloth's `FastLanguageModel` for 2x speed on free T4
   - Use TRL's `SFTTrainer` for the training loop
   - Log loss curves and learning rate to W&B
   - Save checkpoints every 500 steps to HuggingFace Hub (resilience against session disconnects)

5. **Merge and save**
   - Merge LoRA adapter into base model
   - Push merged model to HuggingFace Hub (private repo)

**Tools:** `unsloth`, `trl`, `transformers`, `peft`, `bitsandbytes`, `wandb`
**Runs on:** Kaggle T4 (free, 30hr/week) or Google Colab (free, T4)

#### 📚 Learn While Building — Stage 2

**🎓 AI Engineering from Scratch — Do these before Stage 2:**

| Lesson | Why Before This Stage |
|--------|----------------------|
| **Phase 10, Lesson 6:** Instruction Tuning — SFT | This IS the technique being used in Stage 2 — explains what supervised fine-tuning does to a base model, why instruction-tuned models follow commands, the difference between pre-training and SFT |
| **Phase 11, Lesson 8:** Fine-Tuning with LoRA & QLoRA | The core method used here — explains why only 1% of parameters get trained, what rank means, how 4-bit quantization makes it fit on a free GPU, the math behind low-rank adaptation in plain language |

**📖 Practical resources:**

| # | Resource | Why Read This → What It Teaches |
|---|----------|---------------------------------|
| 1 | [Sebastian Raschka — Practical Tips for Finetuning LLMs](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) | Best practical LoRA guide → teaches rank, alpha, which layers to target, when multi-epoch hurts, "alpha = 2×rank" heuristic |
| 2 | [Unsloth Notebooks](https://github.com/unslothai/unsloth#-notebooks) | Click the Qwen 2.5 notebook → walk through every cell: model loading, LoRA config, training, saving. Copy-paste starting point |
| 3 | [TRL SFTTrainer Docs](https://huggingface.co/docs/trl/sft_trainer) | The trainer class used in Step 4 → teaches dataset format, chat template handling, packing, `assistant_only_loss` |
| 4 | [HuggingFace Smol Course — Ch.1 SFT](https://huggingface.co/learn/smol-course/unit1/1) | Free mini-course → teaches why loss is computed only on assistant tokens, what convergence looks like, how to read training logs |
| 5 | [W&B Quickstart](https://docs.wandb.ai/quickstart/) | Setup in 5 min → teaches how to log metrics, compare runs, share dashboard links |

---

### Stage 3: Preference Alignment (DPO)

**Objective:** Align the SFT model with human preferences — teach it to prefer high-quality responses over mediocre ones.

**Input:** SFT model from Stage 2 + preference pairs dataset
**Output:** DPO-aligned LoRA adapter

**Steps:**

1. **Create preference pairs**
   - For each ticket in the validation set, generate 2 responses:
     - `chosen`: the human-approved response from the dataset
     - `rejected`: a lower-quality response (from the SFT model's first draft, or a deliberately degraded version)
   - Alternative: Use `HuggingFaceH4/ultrafeedback_binarized` for general preference learning

2. **Configure DPO training**
   ```
   Beta: 0.1 (controls divergence from SFT model — lower = stronger preference learning)
   Epochs: 1
   Learning rate: 5e-5 (lower than SFT to avoid catastrophic forgetting)
   Batch size: 4
   Max sequence length: 2048
   ```

3. **Train with TRL's DPOTrainer**
   - Load SFT model as both the model and reference model
   - Log preference accuracy and reward margins to W&B
   - Save DPO adapter to HuggingFace Hub

4. **Merge and save**
   - Merge DPO adapter into SFT model
   - Push final aligned model to HuggingFace Hub

**Tools:** `trl` (DPOTrainer), `unsloth`, `wandb`
**Runs on:** Same Kaggle/Colab session as Stage 2

#### 📚 Learn While Building — Stage 3

**🎓 AI Engineering from Scratch — Do these before Stage 3:**

| Lesson | Why Before This Stage |
|--------|----------------------|
| **Phase 10, Lesson 7:** RLHF — Reward Model + PPO | Explains the original alignment approach (RLHF) that DPO replaces — need to understand what problem DPO solves and why it is simpler. Skipping this makes DPO feel like magic instead of an improvement |
| **Phase 10, Lesson 8:** DPO — Direct Preference Optimization | This IS the technique used in Stage 3 — explains the chosen/rejected pair setup, the beta parameter, how the model learns to prefer good responses without a separate reward model |

**📖 Practical resources:**

| # | Resource | Why Read This → What It Teaches |
|---|----------|---------------------------------|
| 1 | [HuggingFace Blog — Fine-tune Llama 2 with DPO](https://huggingface.co/blog/dpo-trl) | Best beginner DPO walkthrough with working code → teaches preference pairs, DPOTrainer, beta parameter, reading reward margins in W&B |
| 2 | [Chip Huyen — RLHF Alternatives](https://huyenchip.com/2023/05/02/rlhf.html) | Why DPO replaced PPO/RLHF in practice → teaches the alignment landscape, why DPO is simpler, when GRPO might be better |
| 3 | [TRL DPOTrainer Docs](https://huggingface.co/docs/trl/dpo_trainer) | The trainer class used in Step 3 → teaches config params, expected dataset format, how beta controls divergence |

---

### Stage 4: Quantization

**Objective:** Compress the aligned model from 16-bit to 4-bit for efficient inference with minimal quality loss.

**Input:** DPO-aligned model from Stage 3
**Output:** Quantized model files in GGUF format (+ optionally GPTQ/AWQ)

**Steps:**

1. **Convert to GGUF**
   ```
   Method: llama.cpp convert + quantize
   Format: Q4_K_M (best balance of size and quality for 4-bit)
   Expected size: ~4.5GB (down from ~14GB FP16)
   ```

2. **Validate quantized model**
   - Run 50 test examples through quantized model
   - Compare outputs to FP16 model outputs
   - Measure: exact match rate on classification, ROUGE-L on response text

3. **(Optional) GPTQ/AWQ quantization**
   - For GPU serving comparison
   - Use `auto-gptq` or `autoawq` with calibration dataset from Stage 1

**Tools:** `llama.cpp`, `auto-gptq` (optional), `autoawq` (optional)
**Runs on:** Laptop CPU (slow but free — ~20–30 min for 7B model)

#### 📚 Learn While Building — Stage 4

**🎓 AI Engineering from Scratch — Do this before Stage 4:**

| Lesson | Why Before This Stage |
|--------|----------------------|
| **Phase 10, Lesson 11:** Quantization: INT8, GPTQ, AWQ, GGUF | This IS the technique used here — explains what happens when weights go from 16-bit to 4-bit, why some formats are for GPU (GPTQ/AWQ) vs CPU (GGUF), what calibration data does, and the quality vs size tradeoff |

**📖 Practical resources:**

| # | Resource | Why Read This → What It Teaches |
|---|----------|---------------------------------|
| 1 | [Maxime Labonne — Introduction to Weight Quantization](https://mlabonne.github.io/blog/posts/Introduction_to_Weight_Quantization.html) | Best visual explainer → teaches what INT4/INT8 means, why models shrink 4x with minimal quality loss, GPTQ vs AWQ vs GGUF |
| 2 | [llama.cpp — Quantization Guide](https://github.com/ggerganov/llama.cpp#quantize) | The actual tool used in Step 1 → teaches the 3 commands to convert and quantize, what Q4_K_M means |
| 3 | [TheBloke's Model Cards on HuggingFace](https://huggingface.co/TheBloke) | Pick any model card → shows size/quality tradeoff table for every quant level, real perplexity numbers |

---

### Stage 5: Serving

**Objective:** Deploy the quantized model as an API endpoint for inference testing and benchmarking.

**Input:** Quantized GGUF model from Stage 4
**Output:** OpenAI-compatible `/v1/chat/completions` endpoint

**Steps:**

1. **Local serving with llama-cpp-python**
   ```
   pip install llama-cpp-python
   python -m llama_cpp.server --model ./model-Q4_K_M.gguf --port 8000
   ```
   - Provides OpenAI-compatible API on localhost
   - Works on CPU (slow) or GPU if available

2. **Alternative: HuggingFace Spaces**
   - Upload model to HuggingFace
   - Create a Gradio-based Space for public demo
   - Free hosting with ZeroGPU for inference

3. **Throughput measurement**
   - Run 100 test tickets through the endpoint
   - Measure: tokens/sec, time-to-first-token, total latency per ticket
   - Calculate: $/1M tokens (based on compute cost)

**Tools:** `llama-cpp-python`, `gradio` (optional), `requests`/`curl`
**Runs on:** Laptop (CPU) or free HuggingFace Space

#### 📚 Learn While Building — Stage 5

**🎓 AI Engineering from Scratch — Do these before Stage 5:**

| Lesson | Why Before This Stage |
|--------|----------------------|
| **Phase 10, Lesson 12:** Inference Optimization | Explains what happens during inference (KV cache, batching, speculative decoding) — need this to understand why quantized models are faster and what throughput metrics mean |
| **Phase 7, Lesson 12:** KV Cache, Flash Attention & Inference Optimization | Deeper dive into the KV cache that llama.cpp and vLLM use — explains why serving is memory-bound, what context length costs, why PagedAttention matters |

**📖 Practical resources:**

| # | Resource | Why Read This → What It Teaches |
|---|----------|---------------------------------|
| 1 | [llama-cpp-python Docs — Server](https://llama-cpp-python.readthedocs.io/en/stable/server/) | The serving tool used in Step 1 → teaches how to start an OpenAI-compatible API in one command, config flags, testing with curl |
| 2 | [vLLM Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html) | Industry-standard LLM server → teaches how production serving works, continuous batching, throughput measurement. Read even if not using vLLM |
| 3 | [Gradio Quickstart](https://www.gradio.app/guides/quickstart) | For the HuggingFace Space demo → teaches how to build a chat UI in 10 lines, deploy free |

---

### Stage 6: Evaluation & Reporting

**Objective:** Measure the fine-tuned model against the prompt-engineering baseline and produce a publishable report.

**Input:** Test set from Stage 1 + fine-tuned model + baseline prompt setup
**Output:** Evaluation report with metrics + model card

**Steps:**

1. **Establish prompt-engineering baseline**
   - Set up GPT-4o (or free alternative: Qwen API / OpenRouter free tier) with:
     - System prompt containing full taxonomy + rules + tone guide (~4,000 tokens)
     - 5 few-shot examples (~2,000 tokens)
   - Run against full test set
   - Record: classification accuracy, response quality (ROUGE-L, BERTScore), latency, cost

2. **Evaluate fine-tuned model**
   - Run same test set through the fine-tuned quantized model
   - Record same metrics
   - Additionally measure: category hallucination rate (outputs outside taxonomy)

3. **LLM-as-Judge evaluation**
   - Use a free LLM to judge response quality on 1–5 scale across:
     - Relevance, helpfulness, tone appropriateness, format compliance
   - Compare scores: baseline vs. fine-tuned

4. **Safety evaluation**
   - Run test set through Llama Guard (or equivalent) to check for unsafe outputs
   - Report safe/unsafe percentages

5. **Generate model card**
   - Use HuggingFace model card template
   - Document: training data, methodology, eval results, limitations, intended use

6. **Produce comparison report**
   ```
   | Metric                    | Prompting Baseline | Fine-Tuned Model |
   |---------------------------|--------------------|------------------|
   | Classification accuracy   | ~78%               | target >90%      |
   | Usable response drafts    | ~60%               | target >80%      |
   | Category hallucination    | ~12%               | target <2%       |
   | Avg latency per ticket    | ~2s                | ~1s              |
   | Cost per 1K tickets       | ~$12–17            | ~$0.04–0.08      |
   | Monthly cost (8K tickets) | ~$96–136           | ~$0.32–0.64      |
   ```

**Tools:** `lm-evaluation-harness`, `rouge-score`, `bert-score`, `llama-guard`
**Runs on:** Kaggle T4 (eval) + laptop (report writing)

#### 📚 Learn While Building — Stage 6

**🎓 AI Engineering from Scratch — Do these before Stage 6:**

| Lesson | Why Before This Stage |
|--------|----------------------|
| **Phase 10, Lesson 10:** Evaluation — Benchmarks, Evals | Explains what MMLU, HellaSwag, ARC actually measure and why — need this to pick the right benchmarks and interpret scores correctly |
| **Phase 11, Lesson 10:** Evaluation & Testing | Goes beyond academic benchmarks into production evaluation — teaches A/B testing, LLM-as-judge, task-specific metrics, and how to build a custom eval suite |

**📖 Practical resources:**

| # | Resource | Why Read This → What It Teaches |
|---|----------|---------------------------------|
| 1 | [Open LLM Leaderboard — About tab](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard) | Click "About" → teaches what each benchmark measures, how scores work, what a good score looks like |
| 2 | [EleutherAI lm-eval README](https://github.com/EleutherAI/lm-evaluation-harness) | The eval tool used here → teaches how to run benchmarks in one command, add custom tasks, compare models |
| 3 | [HuggingFace Evaluate Library](https://huggingface.co/docs/evaluate/index) | The metrics library → teaches ROUGE-L (word overlap), BERTScore (semantic similarity), how to compute in 3 lines |
| 4 | [Maxime Labonne — LLM AutoEval](https://mlabonne.github.io/blog/posts/2024-04-22_LLM_AutoEval.html) | LLM-as-Judge setup → teaches how to prompt a judge model, scoring rubrics, pitfalls (position bias, verbosity bias) |
| 5 | [HuggingFace — Model Card Guide](https://huggingface.co/docs/hub/model-cards) | Model card template → teaches what to document, standard format, fill-in-the-blank template |

---

## Tech Stack

### Core (all free, open source)

| Component | Tool | Why this one |
|-----------|------|-------------|
| **Data processing** | `datasets`, `datasketch`, `presidio` | HuggingFace ecosystem, battle-tested, pip-installable |
| **Training** | `unsloth` + `trl` (SFTTrainer, DPOTrainer) | Unsloth halves VRAM — makes T4 viable for 7B models |
| **Base model** | Qwen 2.5 7B (or Llama 3.1 8B) | Best open-weight models in the 7–8B class |
| **Experiment tracking** | Weights & Biases (free tier) | Industry standard, integrates with TRL |
| **Quantization** | `llama.cpp` | GGUF is the universal format, runs anywhere |
| **Serving** | `llama-cpp-python` | OpenAI-compatible API, CPU + GPU |
| **Evaluation** | `lm-evaluation-harness`, `rouge-score` | EleutherAI standard, used by Open LLM Leaderboard |
| **Storage** | HuggingFace Hub (private repos) | Free, versioned, integrates with everything |

### Infrastructure (all free tier)

| Resource | Provider | Allocation |
|----------|----------|-----------|
| **GPU compute** | Kaggle Notebooks | 2× T4 or 1× P100, 30hr/week |
| **GPU compute (backup)** | Google Colab | T4, ~4hr sessions |
| **Model hosting** | HuggingFace Spaces | Free CPU inference + ZeroGPU |
| **Experiment tracking** | W&B | Free for personal use |
| **Data processing** | Local laptop | CPU only, no GPU needed |

---

## Prerequisites & Setup

### Accounts needed (all free)

- [ ] **Kaggle account** — for GPU compute (verify phone number to enable GPU)
- [ ] **HuggingFace account** — for dataset access, model hosting, and Spaces
- [ ] **Weights & Biases account** — for experiment tracking
- [ ] **OpenRouter account** (optional) — for free-tier API access to run the prompting baseline

### Local environment

- [ ] Python 3.10+
- [ ] `pip install datasets datasketch presidio-analyzer presidio-anonymizer`
- [ ] `pip install llama-cpp-python` (for local serving)
- [ ] Git (for version control)

### Kaggle notebook environment

- [ ] Enable GPU (T4) in notebook settings
- [ ] Install in notebook: `!pip install unsloth trl peft bitsandbytes wandb`
- [ ] Set W&B API key as Kaggle secret
- [ ] Set HuggingFace token as Kaggle secret (for model push)

### Dataset

- [ ] Download `bitext/Bitext-customer-support-llm-chatbot-training-dataset` from HuggingFace
- [ ] Alternatively: prepare custom support ticket data in CSV/JSON format with columns: `ticket_text`, `category`, `response`

---

## Evaluation & Success Metrics

### Primary metrics (must-hit)

| Metric | Baseline (prompting) | Target (fine-tuned) | How measured |
|--------|---------------------|--------------------|----|
| Classification accuracy | ~78% | **>90%** | Exact match on test set categories |
| Usable response rate | ~60% | **>80%** | LLM-as-judge score ≥4/5 |
| Category hallucination | ~12% | **<2%** | % of outputs outside valid taxonomy |

### Secondary metrics (nice-to-have)

| Metric | Baseline | Target | How measured |
|--------|----------|--------|----|
| ROUGE-L (response quality) | ~0.35 | **>0.50** | Against human-written responses |
| Avg latency per ticket | ~2s (API) | **<1s** (local) | End-to-end inference time |
| Cost per 1K tickets | ~$12–17 | **<$1** | API cost or compute cost |
| Unsafe output rate | unknown | **<1%** | Llama Guard classification |

### Verification checklist

- [ ] Data pipeline produces clean JSONL with zero PII leaks
- [ ] SFT training loss curve shows convergence (not divergence or plateau)
- [ ] DPO preference accuracy >70% on held-out pairs
- [ ] Quantized model outputs match FP16 model on >95% of test examples
- [ ] API endpoint returns valid JSON for all test inputs
- [ ] Before/after comparison shows measurable improvement on all primary metrics

---

## Cost Analysis

### Training cost

| Resource | Provider | Cost |
|----------|----------|------|
| Data processing | Laptop CPU | **$0** |
| SFT training (~2–3 hrs on T4) | Kaggle free tier | **$0** |
| DPO training (~1 hr on T4) | Kaggle free tier | **$0** |
| Quantization (~30 min on CPU) | Laptop | **$0** |
| Experiment tracking | W&B free tier | **$0** |
| Model storage | HuggingFace Hub | **$0** |
| **Total training cost** | | **$0** |

### Inference cost comparison (monthly, 8,000 tickets)

| Approach | API/Compute cost | Human rework cost* | **Total** |
|----------|------------------|--------------------|-----------|
| GPT-4o + system prompt | $96–136 | ~$6,125 (46% bad × 4min × $25/hr) | **$6,221–6,261** |
| Fine-tuned 8B (self-hosted) | $0.32–0.64 | ~$2,133 (16% bad × 4min × $25/hr) | **$2,133–2,134** |
| **Annual savings** | | | **~$48,000/year** |

*Human rework cost assumes $25/hr fully loaded support agent cost, 4 minutes per rework.*

---

## References & Citations

1. **Menlo Ventures.** "The State of Generative AI in the Enterprise, 2024." — 31% enterprise adoption for support chatbots, 2nd highest after code copilots. https://menlovc.com/2024-the-state-of-generative-ai-in-the-enterprise/

2. **Boston Consulting Group.** "From Potential to Profit with GenAI, 2024." — 62% of leaders cite talent shortage; customer service in top 3 functions for GenAI investment; 90% of leaders in pilot or wait mode. https://www.bcg.com/publications/2024/from-potential-to-profit-with-genai

3. **Klarna.** "Klarna AI Assistant Handles Two-Thirds of Customer Service Chats in Its First Month." Press release, Feb 2024. — 2.3M conversations, 700 FTE equivalent, $40M projected savings, 11min→2min resolution. https://www.klarna.com/international/press/klarna-ai-assistant-handles-two-thirds-of-customer-service-chats-in-its-first-month/

4. **Zendesk.** "AI in Customer Service." — Unity deflected 8,000 tickets, saved $1.3M. https://www.zendesk.com/blog/ai-customer-service/

5. **Replit.** "Replit Code v1.5." — Fine-tuned 3B model outperforms CodeLlama 7B on HumanEval and Multi-PLe benchmarks. https://www.replit.com/blog/replit-code-v1_5

6. **OpenAI.** "GPT-4o Fine-Tuning." — Cosine's Genie: SWE-bench 19.27%→30.08%; Distyl: #1 on BIRD-SQL at 71.83%. https://openai.com/index/gpt-4o-fine-tuning/

7. **Honeycomb.** "The Hard Stuff Nobody Talks About LLM." — 5,000+ field schemas, 90%⁵=59% accuracy degradation, chaining limitations. https://honeycomb.io/blog/hard-stuff-nobody-talks-about-llm

8. **Anyscale.** "Fine-Tuning Is for Form, Not Facts." — Core insight on fine-tuning for style/format vs. RAG for factual knowledge. https://www.anyscale.com/blog/fine-tuning-is-for-form-not-facts

---

## Project Timeline

| Week | Stage | Deliverable |
|------|-------|-------------|
| 1 | Data processing + baseline setup | Clean dataset + prompting baseline metrics |
| 2 | SFT training + DPO alignment | Trained model on HuggingFace Hub |
| 3 | Quantization + serving | GGUF model + running API endpoint |
| 4 | Evaluation + report + model card | Before/after comparison + LinkedIn post |

---

## Directory Structure

```
llm-finetuning-field-notes/
├── plan.md                    ← This file
├── data/
│   ├── raw/                   ← Original dataset
│   ├── processed/             ← Clean, deduplicated, PII-free
│   └── preference/            ← DPO preference pairs
├── notebooks/
│   ├── 01_data_processing.ipynb
│   ├── 02_sft_training.ipynb       ← Run on Kaggle
│   ├── 03_dpo_training.ipynb       ← Run on Kaggle
│   ├── 04_quantization.ipynb
│   ├── 05_baseline_eval.ipynb
│   └── 06_finetuned_eval.ipynb
├── src/
│   ├── data_pipeline.py
│   ├── eval_utils.py
│   └── serve.py
├── results/
│   ├── baseline_metrics.json
│   ├── finetuned_metrics.json
│   └── comparison_report.md
├── model_card.md
└── README.md                  ← LinkedIn-ready project summary
```

---

*This pipeline is designed to be fully reproducible at zero cost using free-tier cloud GPU resources. Every stage produces a versioned artifact. The final deliverable is not just a fine-tuned model — it is a measured, end-to-end comparison proving when and why fine-tuning outperforms prompt engineering, backed by industry evidence.*
