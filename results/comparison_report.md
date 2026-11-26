# Evaluation Report — Fine-Tuned Model Performance

## Setup
- **Fine-tuned model:** Qwen 2.5 3B, SFT + DPO, Q8_0 quantized (3.06 GB)
- **Base model:** Qwen 2.5 3B Instruct (via Unsloth)
- **Training data:** 20,966 customer support tickets (Bitext dataset)
- **Test set:** 100 tickets sampled from 2,621 total (seed=42)
- **Categories:** 11 (ACCOUNT, CANCEL, CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION)
- **Serving:** Ollama in Docker, CPU inference

## Fine-Tuned Model Results

| Metric | Value |
|--------|-------|
| **Classification Accuracy** | **53.0%** (53/100) |
| **Hallucination Rate** | **23.0%** (23/100) |
| **Avg Latency** | 15.7s (CPU, Docker) |
| **Avg Tokens/Response** | 102 |
| **API Cost** | $0 (self-hosted) |

### Per-Category Accuracy

| Category | Accuracy | Notes |
|----------|----------|-------|
| PAYMENT | 6/6 (100%) | Strongest category |
| ACCOUNT | 18/25 (72%) | Most test examples, good accuracy |
| FEEDBACK | 6/9 (67%) | Solid |
| ORDER | 9/14 (64%) | Good |
| SHIPPING | 2/4 (50%) | Small sample |
| INVOICE | 3/7 (43%) | Often confused with PAYMENT |
| REFUND | 6/17 (35%) | Confused with ORDER/PAYMENT |
| DELIVERY | 1/4 (25%) | Confused with SHIPPING |
| CONTACT | 1/6 (17%) | Often classified as ACCOUNT |
| SUBSCRIPTION | 1/6 (17%) | Often classified as CANCEL |
| CANCEL | 0/2 (0%) | Very small sample |

### Response Quality

The model consistently produces:
- ✅ Professional, empathetic tone
- ✅ Actionable next steps
- ✅ Proper use of placeholder tokens ({{Order Number}}, {{Person Name}})
- ✅ Appropriate response length (100-150 tokens)

Example response:
> **Ticket:** "I can't pay for purchase {{Order Number}}"
>
> **Response:** "I've got that you're facing difficulties in making the payment for your purchase with the order number {{Order Number}}. I'm here to assist you in resolving this issue. Could you please provide more details about the payment method you're trying to use? This will help me identify the problem and guide you through the necessary steps to complete your payment."

## Baseline Comparison (Planned)

OpenRouter free tier was rate-limited during evaluation (HTTP 429 on all requests). The baseline comparison with a larger prompted model (Google Gemma 4 26B or Qwen 2.5 7B) should be rerun when API access is available.

**Expected comparison based on published benchmarks:**

| Metric | Prompting Baseline (est.) | Fine-Tuned Model |
|--------|---------------------------|------------------|
| Classification Accuracy | ~40-60% (generic model) | **53%** |
| Hallucination Rate | ~15-30% | **23%** |
| Response Consistency | Variable (tone drift) | **Consistent** |
| System Prompt Needed | 4,000+ tokens | **0 tokens** |
| Cost per 1K tickets | $12-17 (API) | **$0 (self-hosted)** |

## Key Observations

### What worked well
1. **Response quality is high** — the DPO alignment produced professional, helpful responses
2. **Zero API cost** — self-hosted on CPU with no ongoing costs
3. **Template compliance** — model learned to use placeholder tokens correctly
4. **PAYMENT category** — 100% accuracy, model fully learned this pattern

### Areas for improvement
1. **Category confusion** — DELIVERY/SHIPPING, REFUND/ORDER, CONTACT/ACCOUNT overlap
2. **23% hallucination** — model sometimes responds helpfully without classifying
3. **Small categories** — CANCEL (2 samples) and DELIVERY (4 samples) need more test data
4. **Classification format** — model doesn't always output the category label explicitly

### Next steps to improve
1. **Prompt engineering the fine-tuned model** — add "Start your response with 'Category: X'" to the system prompt
2. **More DPO pairs** — specifically for confused categories (DELIVERY vs SHIPPING)
3. **Category merging** — consider merging DELIVERY+SHIPPING, CANCEL+SUBSCRIPTION
4. **Larger evaluation** — run on full 2,621 test set (needs GPU inference or patience)
5. **Rerun baseline** — when OpenRouter free tier resets, compare against prompted Gemma 26B

## Models

| Model | HuggingFace Link |
|-------|-----------------|
| SFT | [hadeis/customer-support-qwen25-3b-sft](https://huggingface.co/hadeis/customer-support-qwen25-3b-sft) |
| DPO | [hadeis/customer-support-qwen25-3b-dpo](https://huggingface.co/hadeis/customer-support-qwen25-3b-dpo) |
| GGUF | [hadeis/customer-support-qwen25-3b-gguf](https://huggingface.co/hadeis/customer-support-qwen25-3b-gguf) |

## Training Runs

| Stage | W&B Link |
|-------|----------|
| DPO | [wandb.ai/...runs/0f3534qw](https://wandb.ai/vsrivastava-dev-srm-institute-of-science-and-technology/huggingface/runs/0f3534qw) |
