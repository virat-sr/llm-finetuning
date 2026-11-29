# Evaluation Report — Fine-Tuning vs Prompt Engineering

## Setup
- **Fine-tuned model:** `customer-support` (Qwen 2.5 3B, SFT + DPO, GGUF), short system prompt (~74 tokens)
- **Baseline:** `qwen2.5:3b`, the same 3B base model without fine-tuning, with taxonomy + rules + 3 few-shot examples (~422 tokens)
- **Test set:** 300 tickets sampled (seed 42) from 2621 held-out test tickets
- **Categories:** 11 (ACCOUNT, CANCEL, CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION)
- **Classification scoring:** strict, the first line must be `Category: <one of the 11>`
- **Reply quality:** ROUGE-L F1 vs the reference reply; pairwise judges `llama3.1:8b`, `gemma2:9b`, each pair judged in both A/B orders (a win needs both orders to agree, otherwise a tie)

## Results

| Metric | Prompting Baseline | Fine-Tuned Model |
|--------|--------------------|------------------|
| Classification Accuracy | 72.7% | 91.7% |
| Invalid Format Rate | 0.0% | 7.7% |
| Reply ROUGE-L (vs reference) | 0.205 | 0.442 |
| Judge Win Rate (llama3.1:8b, decisive pairs) | 94.8% | 5.2% |
| Judge Win Rate (gemma2:9b, decisive pairs) | 64.6% | 35.4% |
| Avg Latency (s) | 0.8 | 0.6 |
| Avg Tokens/Response | 61 | 38 |

**Judges** (fine-tuned vs baseline, per pair after both orders)

| Judge | FT wins | Baseline wins | Ties | FT win rate (decisive) | 95% CI | p (sign test) | Picks A |
|---|---|---|---|---|---|---|---|
| `llama3.1:8b` | 13 | 237 | 49 | 5.2% | 3%–9% | 0.0 | 46% |
| `gemma2:9b` | 84 | 153 | 62 | 35.4% | 30%–42% | 0.0 | 42% |

**Most common mistakes (expected → predicted)**
- Baseline: ACCOUNT → SUBSCRIPTION (12), REFUND → INVOICE (8), DELIVERY → SHIPPING (8), ORDER → CANCEL (6), ACCOUNT → ORDER (6)
- Fine-tuned: DELIVERY → INVALID (20), SUBSCRIPTION → INVALID (3), FEEDBACK → REFUND (1)
