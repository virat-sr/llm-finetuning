# Evaluation Report — Fine-Tuning vs Prompt Engineering

## Setup
- **Fine-tuned model:** `customer-support` (Qwen 2.5 3B, SFT + DPO, GGUF), short system prompt (~74 tokens)
- **Baseline:** `qwen2.5:3b`, the same 3B base model without fine-tuning, with taxonomy + rules + 3 few-shot examples (~422 tokens)
- **Test set:** 100 tickets sampled (seed 42) from 2621 held-out test tickets
- **Categories:** 11 (ACCOUNT, CANCEL, CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION)
- **Classification scoring:** strict, the first line must be `Category: <one of the 11>`
- **Reply quality:** ROUGE-L F1 vs the reference reply; pairwise judge `qwen2.5:7b` with random A/B order

## Results

| Metric | Prompting Baseline | Fine-Tuned Model |
|--------|--------------------|------------------|
| Classification Accuracy | 70.0% | 0.0% |
| Invalid Format Rate | 0.0% | 99.0% |
| Reply ROUGE-L (vs reference) | 0.245 | 0.331 |
| Judge Win Rate (qwen2.5:7b) | 45.5% | 54.5% |
| Avg Latency (s) | 1.3 | 2.0 |
| Avg Tokens/Response | 61 | 101 |

**Most common mistakes (expected → predicted)**
- Baseline: REFUND → INVOICE (6), ACCOUNT → SUBSCRIPTION (5), ACCOUNT → ORDER (4), ORDER → DELIVERY (3), ORDER → CANCEL (2)
- Fine-tuned: ACCOUNT → INVALID (25), REFUND → INVALID (16), ORDER → INVALID (14), FEEDBACK → INVALID (9), INVOICE → INVALID (7)
