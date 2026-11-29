#!/bin/bash
# =============================================================================
# Mac Setup Script for Fine-Tuning Pipeline
# =============================================================================
# Run this after transferring the project to your Mac.
# It downloads the large files and sets up the environment.
#
# Usage:
#   chmod +x setup_mac.sh
#   ./setup_mac.sh                   # v2 model (Q4_K_M) — after retraining on Kaggle
#   MODEL_VERSION=v1 ./setup_mac.sh  # original v1 model (Q8_0)
# =============================================================================

set -e

MODEL_VERSION="${MODEL_VERSION:-v2}"
if [ "$MODEL_VERSION" = "v1" ]; then
    GGUF_REPO="hadeis/customer-support-qwen25-3b-gguf"
    GGUF_FILE="Qwen2.5-3B-Instruct.Q8_0.gguf"
else
    GGUF_REPO="hadeis/customer-support-qwen25-3b-gguf-v2"
    GGUF_FILE="customer-support-3b-v2.Q4_K_M.gguf"
fi

echo "============================================"
echo "  Fine-Tuning Pipeline — Mac Setup"
echo "============================================"
echo ""

# ── Step 1: Python virtual environment ──
echo "📦 Step 1: Creating Python virtual environment..."
if command -v uv &> /dev/null; then
    uv venv .venv --python 3.12
    source .venv/bin/activate
    uv pip install python-dotenv huggingface-hub requests
else
    python3 -m venv .venv
    source .venv/bin/activate
    pip install python-dotenv huggingface-hub requests
fi
echo "✅ Virtual environment ready"
echo ""

# If the Q4_K_M export failed in Stage 4 (it did in v1), fall back to Q8_0
if [ "$MODEL_VERSION" != "v1" ]; then
    GGUF_FILE=$(python3 -c "
from huggingface_hub import list_repo_files
files = list_repo_files('$GGUF_REPO')
q4, q8 = 'customer-support-3b-v2.Q4_K_M.gguf', 'customer-support-3b-v2.Q8_0.gguf'
print(q4 if q4 in files else q8)
") || { echo "❌ Can't read $GGUF_REPO — has the v2 model been trained and quantized on Kaggle yet? (Or run MODEL_VERSION=v1 ./setup_mac.sh)"; exit 1; }
fi

# ── Step 2: Download the GGUF model ──
echo "📦 Step 2: Downloading $MODEL_VERSION model from HuggingFace ($GGUF_REPO/$GGUF_FILE)..."
mkdir -p models
if [ -f "models/$GGUF_FILE" ]; then
    echo "✅ GGUF already downloaded, skipping"
else
    python3 -c "
from huggingface_hub import hf_hub_download
import os
path = hf_hub_download(
    repo_id='$GGUF_REPO',
    filename='$GGUF_FILE',
    local_dir='models',
)
size_gb = os.path.getsize(path) / (1024**3)
print(f'Downloaded: {path} ({size_gb:.2f} GB)')
"
fi
echo ""

# ── Step 3: Install Ollama (if not installed) ──
echo "📦 Step 3: Checking Ollama..."
if command -v ollama &> /dev/null; then
    echo "✅ Ollama already installed"
elif command -v docker &> /dev/null; then
    echo "✅ Docker available — will use Ollama via Docker"
    echo "   Run: docker compose up -d"
else
    echo "⚠️  Neither Ollama nor Docker found."
    echo "   Install Ollama: https://ollama.com/download/mac"
    echo "   Or install Docker Desktop for Mac"
    echo ""
    echo "   With Ollama (recommended on Mac):"
    echo "     brew install ollama"
    echo "     ollama serve &"
    echo ""
    echo "   With Docker:"
    echo "     docker compose up -d"
fi
echo ""

# ── Step 4: Create the model in Ollama ──
echo "📦 Step 4: Creating model in Ollama..."
if command -v ollama &> /dev/null; then
    # Native Ollama — use local path in Modelfile
    # Same system prompt as training (src/formatting.py), shared with the Docker Modelfile
    sed "s|^FROM .*|FROM ./models/$GGUF_FILE|" Modelfile > Modelfile.local
    ollama create customer-support -f Modelfile.local
    echo "✅ Model created! Test it:"
    echo "   ollama run customer-support 'Ticket: I was charged twice'"

    # Vanilla 3B baseline for Stage 6 (same base model, no fine-tuning)
    echo "📦 Pulling baseline qwen2.5:3b for evaluation..."
    ollama pull qwen2.5:3b
elif command -v docker &> /dev/null; then
    echo "Start Docker first, then run:"
    echo "   docker compose up -d"
    echo "   docker exec llm-finetuning-field-notes-ollama-1 ollama create customer-support -f //Modelfile"
else
    echo "⚠️  Skipped — install Ollama or Docker first"
fi
echo ""

# ── Step 5: Verify ──
echo "============================================"
echo "  Setup Complete!"
echo "============================================"
echo ""
echo "Files:"
echo "  data/processed/   — Training data (train/val/test.jsonl)"
echo "  models/           — Quantized GGUF model ($GGUF_FILE)"
echo "  notebooks/        — Stage 2-6 scripts"
echo "  src/              — Stage 1 data pipeline"
echo "  results/          — Evaluation metrics"
echo ""
echo "Quick test:"
echo "  curl http://localhost:11434/v1/chat/completions \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"model\":\"customer-support\",\"messages\":[{\"role\":\"user\",\"content\":\"I was charged twice\"}]}'"
echo ""
echo "To run evaluation (Stage 6) — fine-tuned vs vanilla qwen2.5:3b, both local:"
echo "  cd notebooks && ../.venv/bin/python -I -X utf8 06_evaluation.py"
echo "  (or on Kaggle: notebooks/06_evaluation_kaggle.ipynb)"
