#!/usr/bin/env bash
# Smoke test: single seed, one density, three estimators.
# Should complete in under 2 minutes and produce one figure.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "============================================="
echo "  Quickstart smoke test"
echo "============================================="
echo ""

# Ensure dependencies
if ! python -c "import torch" 2>/dev/null; then
    echo "Installing dependencies..."
    pip install -r requirements.txt -q
fi

echo "[1/3] Running synthetic experiment (quickstart config)..."
python -m src.main --experiment quickstart
echo ""

echo "[2/3] Running tests..."
python -m pytest tests/ -x -q --tb=short 2>&1 | tail -20
echo ""

echo "[3/3] Done!"
echo "  Results: results/quickstart/"
echo "  Figures: figures/"
echo ""
echo "Smoke test passed."
