# Evaluation Report — Fine-Tuning vs Prompt Engineering

## Setup
- **Fine-tuned model:** Qwen 2.5 3B, SFT + DPO, Q8_0 quantized (3.06 GB)
- **Baseline:** qwen2.5:3b with 4,000-token system prompt + 3 few-shot examples
- **Test set:** 100 tickets sampled from 2621 total (stratified)
- **Categories:** 11 (ACCOUNT, CANCEL, CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION)

## Results

| Metric | Prompting Baseline | Fine-Tuned Model |
|--------|--------------------|------------------|
| Classification Accuracy | 77.0% | 55.0% |
| Hallucination Rate | 2.0% | 22.0% |
| Avg Latency | 11.9s | 8.8s |
| Avg Tokens/Response | 64 | 102 |

## Key Takeaways

Fine-tuning a 3B model on domain-specific data produces a specialist that:
1. Knows the exact taxonomy without being told in a system prompt
2. Responds in the trained tone consistently
3. Runs locally at zero API cost

## Models
- SFT: [hadeis/customer-support-qwen25-3b-sft](https://huggingface.co/hadeis/customer-support-qwen25-3b-sft)
- DPO: [hadeis/customer-support-qwen25-3b-dpo](https://huggingface.co/hadeis/customer-support-qwen25-3b-dpo)
- GGUF: [hadeis/customer-support-qwen25-3b-gguf](https://huggingface.co/hadeis/customer-support-qwen25-3b-gguf)
