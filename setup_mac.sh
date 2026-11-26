#!/bin/bash
# =============================================================================
# Mac Setup Script for Fine-Tuning Pipeline
# =============================================================================
# Run this after transferring the project to your Mac.
# It downloads the large files and sets up the environment.
#
# Usage:
#   chmod +x setup_mac.sh
#   ./setup_mac.sh
# =============================================================================

set -e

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

# ── Step 2: Download the GGUF model ──
echo "📦 Step 2: Downloading quantized model from HuggingFace (3.06 GB)..."
mkdir -p models
if [ -f "models/Qwen2.5-3B-Instruct.Q8_0.gguf" ]; then
    echo "✅ GGUF already downloaded, skipping"
else
    python3 -c "
from huggingface_hub import hf_hub_download
import os
path = hf_hub_download(
    repo_id='hadeis/customer-support-qwen25-3b-gguf',
    filename='Qwen2.5-3B-Instruct.Q8_0.gguf',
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
    cat > Modelfile.local << 'EOF'
FROM ./models/Qwen2.5-3B-Instruct.Q8_0.gguf

SYSTEM "You are a customer support agent. For each ticket, provide:
1. Category (e.g., BILLING, ORDER, REFUND, ACCOUNT, DELIVERY, SUBSCRIPTION)
2. A helpful, professional response.
Be specific, actionable, and empathetic."

PARAMETER temperature 0.7
PARAMETER num_ctx 1024
EOF
    ollama create customer-support -f Modelfile.local
    echo "✅ Model created! Test it:"
    echo "   ollama run customer-support 'Ticket: I was charged twice'"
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
echo "  models/           — Quantized GGUF model (3.06 GB)"
echo "  notebooks/        — Stage 2-6 scripts"
echo "  src/              — Stage 1 data pipeline"
echo "  results/          — Evaluation metrics"
echo ""
echo "Quick test:"
echo "  curl http://localhost:11434/v1/chat/completions \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"model\":\"customer-support\",\"messages\":[{\"role\":\"user\",\"content\":\"I was charged twice\"}]}'"
echo ""
echo "To run evaluation (Stage 6):"
echo "  1. Add your OpenRouter API key to .env"
echo "  2. cd notebooks && python 06_evaluation.py"
