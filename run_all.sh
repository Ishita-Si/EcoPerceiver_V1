#!/usr/bin/env bash
# ============================================================
#  run_all.sh — One-shot script: install → train → evaluate → inspect
#
#  Usage (CPU, synthetic data, quick smoke-test):
#      bash run_all.sh
#
#  Usage (real CarbonSense data, full experiment):
#      DATA_DIR=/path/to/carbonsense_v2 EPOCHS=50 bash run_all.sh
# ============================================================

set -euo pipefail

DATA_DIR="${DATA_DIR:-}"
EPOCHS="${EPOCHS:-10}"
BATCH="${BATCH:-32}"
SYNTH="${SYNTH:-2000}"
LATENT="${LATENT:-64}"
HEADS="${HEADS:-4}"
EXPERTS="${EXPERTS:-8}"
TOP_K="${TOP_K:-2}"
LAYERS="${LAYERS:-wcswcs}"
SEED="${SEED:-42}"

echo "╔══════════════════════════════════════════╗"
echo "║      EcoPerceiverMoE — Full Pipeline     ║"
echo "╚══════════════════════════════════════════╝"
echo ""
echo "Settings:"
echo "  Data dir     : ${DATA_DIR:-'(synthetic)'}"
echo "  Epochs       : $EPOCHS"
echo "  Batch size   : $BATCH"
echo "  Latent dim   : $LATENT"
echo "  Num heads    : $HEADS"
echo "  Num experts  : $EXPERTS"
echo "  Top-k        : $TOP_K"
echo "  Layers       : $LAYERS"
echo "  Seed         : $SEED"
echo ""

# ── Step 1: Install ──────────────────────────────────────────────────────────
echo "── Step 1/4: Installing package ──"
pip install -e . --quiet --break-system-packages 2>/dev/null || pip install -e . --quiet
echo "  Done."
echo ""

# ── Step 2: Train all ablations ──────────────────────────────────────────────
echo "── Step 2/4: Training all 4 ablations ──"
DATA_ARG=""
if [ -n "$DATA_DIR" ]; then
    DATA_ARG="--data_dir $DATA_DIR"
fi

python train_moe.py \
    $DATA_ARG \
    --run_all_ablations \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH" \
    --num_synthetic "$SYNTH" \
    --latent_dim "$LATENT" \
    --num_heads "$HEADS" \
    --num_experts "$EXPERTS" \
    --top_k "$TOP_K" \
    --layers "$LAYERS" \
    --seed "$SEED" \
    --output_dir outputs/
echo ""

# ── Step 3: Generate plots ───────────────────────────────────────────────────
echo "── Step 3/4: Generating evaluation plots ──"
python evaluate.py \
    --results outputs/all_results.json \
    --output_dir outputs/plots/
echo ""

# ── Step 4: Inspect MoE checkpoint ──────────────────────────────────────────
echo "── Step 4/4: Inspecting MoE checkpoint ──"
python inspect_moe.py \
    --num_samples 300 \
    --batch_size "$BATCH" \
    --context_length 16 \
    --latent_dim "$LATENT" \
    --num_heads "$HEADS" \
    --num_experts "$EXPERTS" \
    --top_k "$TOP_K" \
    --layers "$LAYERS"
echo ""

echo "╔══════════════════════════════════════════╗"
echo "║            Pipeline complete!            ║"
echo "╠══════════════════════════════════════════╣"
echo "║  outputs/all_results.json  — raw metrics ║"
echo "║  outputs/plots/dashboard.png — main fig  ║"
echo "║  outputs/plots/*.png       — all figures ║"
echo "║  outputs/*_best.pt         — checkpoints ║"
echo "╚══════════════════════════════════════════╝"
