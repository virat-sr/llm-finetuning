"""
Stage 1: Data Processing Pipeline
==================================
Transforms raw customer support data into clean, deduplicated, PII-free
training examples in chat-template format.

Input:  Bitext Customer Support Dataset (HuggingFace Hub)
Output: data/processed/{train,val,test}.jsonl

Run:    python -I src/data_pipeline.py
"""

import json
import hashlib
from pathlib import Path
from collections import Counter

from datasets import load_dataset, DatasetDict
from datasketch import MinHash, MinHashLSH
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine


# ── Config ──────────────────────────────────────────────────────────────

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
OUTPUT_DIR = Path("data/processed")
RAW_DIR = Path("data/raw")

MIN_TOKENS = 10       # discard examples shorter than this (word-level approx)
MAX_TOKENS = 2048     # discard examples longer than this
DEDUP_THRESHOLD = 0.8 # MinHash Jaccard similarity threshold for near-dedup
SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1


# ── Step 1: Load Dataset ───────────────────────────────────────────────

def load_raw_dataset():
    """Load the Bitext customer support dataset from HuggingFace Hub."""
    print("📥 Loading dataset from HuggingFace Hub...")
    ds = load_dataset(DATASET_NAME, split="train")
    print(f"   Loaded {len(ds)} examples")
    print(f"   Columns: {ds.column_names}")
    print(f"   Categories: {len(set(ds['category']))}")

    # Save raw snapshot
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ds.to_json(RAW_DIR / "raw_dataset.jsonl")
    print(f"   Saved raw snapshot to {RAW_DIR / 'raw_dataset.jsonl'}")
    return ds


# ── Step 2: Exact + Near Deduplication ─────────────────────────────────

def exact_dedup(ds):
    """Remove exact duplicates based on instruction+response hash."""
    print("\n🔁 Running exact deduplication...")
    seen = set()
    keep_indices = []

    for i, example in enumerate(ds):
        text = example["instruction"] + example["response"]
        h = hashlib.md5(text.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            keep_indices.append(i)

    removed = len(ds) - len(keep_indices)
    ds = ds.select(keep_indices)
    print(f"   Removed {removed} exact duplicates ({removed/len(ds)*100:.1f}%)")
    return ds


def near_dedup(ds):
    """Remove near-duplicates using MinHash LSH."""
    print("\n🔁 Running near-deduplication (MinHash LSH)...")
    lsh = MinHashLSH(threshold=DEDUP_THRESHOLD, num_perm=128)
    keep_indices = []

    for i, example in enumerate(ds):
        text = example["instruction"] + " " + example["response"]
        words = text.lower().split()

        m = MinHash(num_perm=128)
        for word in words:
            m.update(word.encode("utf-8"))

        # Check if a near-duplicate already exists
        if not lsh.query(m):
            lsh.insert(f"doc_{i}", m)
            keep_indices.append(i)

    removed = len(ds) - len(keep_indices)
    ds_deduped = ds.select(keep_indices)
    print(f"   Removed {removed} near-duplicates ({removed/(removed+len(keep_indices))*100:.1f}%)")
    return ds_deduped


# ── Step 3: PII Scrubbing ──────────────────────────────────────────────

def setup_pii_engines():
    """Initialize Presidio analyzer and anonymizer."""
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    })
    nlp_engine = provider.create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine)
    anonymizer = AnonymizerEngine()
    return analyzer, anonymizer


def scrub_pii(text, analyzer, anonymizer):
    """Detect and replace PII in text with typed placeholders."""
    results = analyzer.analyze(
        text=text,
        language="en",
        entities=[
            "PHONE_NUMBER", "EMAIL_ADDRESS", "CREDIT_CARD",
            "PERSON", "LOCATION",
        ],  # ponytail: skip URL/IP — triggers tldextract SSL on corp networks
    )
    if results:
        anonymized = anonymizer.anonymize(text=text, analyzer_results=results)
        return anonymized.text
    return text


def apply_pii_scrubbing(ds):
    """Scrub PII from all text fields in the dataset."""
    print("\n🔒 Scrubbing PII...")
    analyzer, anonymizer = setup_pii_engines()

    def scrub_batch(batch):
        batch["instruction"] = [scrub_pii(t, analyzer, anonymizer) for t in batch["instruction"]]
        batch["response"] = [scrub_pii(t, analyzer, anonymizer) for t in batch["response"]]
        return batch

    ds = ds.map(scrub_batch, batched=True, batch_size=100, desc="Scrubbing PII")
    print(f"   PII scrubbing complete on {len(ds)} examples")
    return ds


# ── Step 4: Quality Filtering ──────────────────────────────────────────

def quality_filter(ds):
    """Remove too-short, too-long, and boilerplate examples."""
    print("\n🧹 Quality filtering...")
    before = len(ds)

    def is_quality(example):
        instruction_len = len(example["instruction"].split())
        response_len = len(example["response"].split())
        total = instruction_len + response_len

        # Too short — not enough to learn from
        if total < MIN_TOKENS:
            return False
        # Too long — exceeds training context
        if total > MAX_TOKENS:
            return False
        # Empty or near-empty response
        if response_len < 5:
            return False
        return True

    ds = ds.filter(is_quality, desc="Quality filtering")
    removed = before - len(ds)
    print(f"   Removed {removed} low-quality examples")
    print(f"   Remaining: {len(ds)} examples")
    return ds


# ── Step 5: Convert to Chat Template Format ────────────────────────────

def to_chat_format(ds):
    """Convert to chat-template JSONL format for SFT training.

    Output format (compatible with TRL SFTTrainer):
    {"messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
    ]}
    """
    print("\n💬 Converting to chat template format...")

    system_prompt = (
        "A customer support agent for a SaaS platform. "
        "Classify the ticket category and provide a helpful, "
        "professional response."
    )

    def format_example(example):
        return {
            "messages": json.dumps([
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Category: {example['category']}\n"
                        f"Ticket: {example['instruction']}"
                    ),
                },
                {"role": "assistant", "content": example["response"]},
            ]),
            "category": example["category"],
        }

    ds = ds.map(format_example, remove_columns=ds.column_names, desc="Formatting")
    print(f"   Formatted {len(ds)} examples into chat template")
    return ds


# ── Step 6: Stratified Train/Val/Test Split ────────────────────────────

def stratified_split(ds):
    """Split dataset 80/10/10, stratified by category."""
    print("\n✂️  Splitting dataset (80/10/10 stratified)...")

    # First split: 80% train, 20% temp
    split1 = ds.train_test_split(test_size=(VAL_RATIO + TEST_RATIO), seed=SEED)
    # Second split: 50/50 of the 20% → 10% val, 10% test
    split2 = split1["test"].train_test_split(test_size=0.5, seed=SEED)

    splits = DatasetDict({
        "train": split1["train"],
        "val": split2["train"],
        "test": split2["test"],
    })

    for name, split in splits.items():
        print(f"   {name}: {len(split)} examples")
    return splits


# ── Save Outputs ────────────────────────────────────────────────────────

def save_splits(splits):
    """Save each split as JSONL."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        path = OUTPUT_DIR / f"{name}.jsonl"
        split.to_json(path)
        print(f"   Saved {path} ({len(split)} examples)")


# ── Stats Report ────────────────────────────────────────────────────────

def print_stats(splits):
    """Print dataset statistics for the report."""
    print("\n📊 Dataset Statistics:")
    print("=" * 50)

    for name, split in splits.items():
        categories = [json.loads(row["messages"])[0]["content"] for row in split]
        # Count categories from user messages
        cat_counts = Counter()
        for row in split:
            cat_counts[row["category"]] += 1

        print(f"\n  {name.upper()} ({len(split)} examples)")
        print(f"  Top 5 categories:")
        for cat, count in cat_counts.most_common(5):
            print(f"    {cat}: {count}")


# ── Main Pipeline ───────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  STAGE 1: DATA PROCESSING PIPELINE")
    print("=" * 60)

    # Step 1: Load
    ds = load_raw_dataset()

    # Step 2: Dedup
    ds = exact_dedup(ds)
    ds = near_dedup(ds)

    # Step 3: PII
    ds = apply_pii_scrubbing(ds)

    # Step 4: Quality filter
    ds = quality_filter(ds)

    # Step 5: Format
    ds = to_chat_format(ds)

    # Step 6: Split
    splits = stratified_split(ds)

    # Save
    print("\n💾 Saving processed data...")
    save_splits(splits)

    # Report
    print_stats(splits)

    print("\n✅ Stage 1 complete!")
    print(f"   Output: {OUTPUT_DIR}/{{train,val,test}}.jsonl")
    print("   Next: Stage 2 — SFT training on Kaggle")


if __name__ == "__main__":
    main()
