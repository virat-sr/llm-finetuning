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
| Classification Accuracy | 71.0% | 95.0% |
| Invalid Format Rate | 0.0% | 2.0% |
| Reply ROUGE-L (vs reference) | 0.240 | 0.365 |
| Judge Win Rate (qwen2.5:7b) | 53.5% | 46.5% |
| Avg Latency (s) | 0.8 | 1.8 |
| Avg Tokens/Response | 61 | 113 |

**Most common mistakes (expected → predicted)**
- Baseline: ACCOUNT → SUBSCRIPTION (7), REFUND → INVOICE (5), ORDER → CANCEL (2), ACCOUNT → ORDER (2), FEEDBACK → INVOICE (2)
- Fine-tuned: CANCEL → REFUND (2), FEEDBACK → INVALID (2)
