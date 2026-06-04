#!/usr/bin/env bash
# Full reproduction: runs the complete experiment grid.
# Expected runtime: ~30-60 minutes on a modern CPU (225 synthetic runs + active + metabench).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "============================================="
echo "  Full reproduction pipeline"
echo "  Expected runtime: ~30-60 min (CPU)"
echo "============================================="
echo ""

# Ensure dependencies
if ! python -c "import torch" 2>/dev/null; then
    echo "Installing dependencies..."
    pip install -r requirements.txt -q
fi

START=$(date +%s)

echo "[1/5] Running tests..."
python -m pytest tests/ -x -q --tb=short
echo ""

echo "[2/5] Running synthetic experiment grid (225 runs)..."
python -m src.main --experiment synthetic
echo ""

echo "[3/5] Running active selection experiment..."
python -m src.main --experiment active
echo ""

echo "[4/5] Running Metabench experiment..."
python -m src.main --experiment metabench || echo "  (Metabench skipped — requires HuggingFace dataset download)"
echo ""

echo "[5/5] Generating all figures..."
python -m src.main --experiment figures
echo ""

END=$(date +%s)
ELAPSED=$((END - START))
echo "============================================="
echo "  Reproduction complete"
echo "  Total time: ${ELAPSED}s"
echo "  Results: results/"
echo "  Figures: figures/"
echo "============================================="
