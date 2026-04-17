# EcoPerceiverMoE

**Ecosystem-Specialised Sparse Mixture-of-Experts for Physics-Informed Carbon Flux Estimation**

> Enhancement of [EcoPerceiver](https://arxiv.org/abs/2406.04940) (ICLR 2025)  
> Author: Ishita Singh · IDD CSE/AI, RGIPT · `24cs2019@rgipt.ac.in`

---

## Quick Start 

```bash
# 1. Install
pip install -e .

# 2. One-shot: train all 4 ablations + plots + inspection
bash run_all.sh

# 3. Or run steps individually:
python train_moe.py --run_all_ablations --epochs 10 --batch_size 32
python evaluate.py
python inspect_moe.py
```

---

## What this project does

EcoPerceiver is the current state-of-the-art for predicting ecosystem carbon fluxes
(NEE, GPP, RECO) from multimodal tower-based and satellite observations.
This project adds two targeted improvements:

| Component | File | What it fixes |
|---|---|---|
| **Sparse MoE FFN** | `ecoperceiver/moe.py` | Homogeneous FFN can't specialise across biomes (Wetlands vs Croplands) |
| **Physics-informed loss** | `ecoperceiver/physics_loss.py` | Pure MSE ignores `NEE = RECO − GPP` and the daytime-sink constraint |

---

## File structure

```
EcoPerceiverMoE/
│
├── ecoperceiver/
│   ├── __init__.py            Clean re-exports for all public classes
│   ├── constants.py           EC_PREDICTORS, IGBP_CODES, DEFAULT_NORM
│   ├── dataset.py             EcoPerceiverDataset (real CarbonSense SQL DB)
│   ├── synthetic_dataset.py   Synthetic data generator — no DB needed
│   ├── components.py          Baseline attention layers, input/output modules
│   ├── model.py               Original EcoPerceiver (for backward compat)
│   ├── moe.py                 ExpertFFN + SparseMoEFFN with load-balance loss
│   ├── physics_loss.py        Carbon balance + daytime sign constraints
│   └── model_moe.py           MoEAttentionLayer + EcoPerceiverMoE
│
├── train_moe.py               Main training + ablation script
├── evaluate.py                Post-training plotting (8 figures)
├── inspect_moe.py             Expert utilisation diagnostics
├── run_all.sh                 One-shot pipeline script
├── setup.py
└── requirements.txt
```

---

## Ablation variants

| Variant | MoE FFN | Physics Loss | Purpose |
|---|---|---|---|
| `baseline_mse` | ✗ | ✗ | Reproduce EcoPerceiver baseline |
| `moe_only` | ✓ | ✗ | Ecosystem specialisation alone |
| `physics_only` | ✗ | ✓ | Domain constraints alone |
| `full` | ✓ | ✓ | Proposed model |

```bash
# Run a single variant
python train_moe.py --experiment full --epochs 20

# Run all 4 and print comparison table
python train_moe.py --run_all_ablations --epochs 20
```

---

## Architecture

### Sparse MoE FFN (`moe.py`)

Replaces the dense two-layer FFN inside **self-attention ('s') layers only**.
Cross-attention layers read inputs — specialisation should happen in latent reasoning.

```
Token → Gate (Linear) → softmax → [p_e0, p_e1, ..., p_e7]
                                         ↓ top-2
                    Expert_3 ──┐
                               ├── weighted sum → output
                    Expert_7 ──┘

Auxiliary loss (Switch Transformer):
  L_aux = num_experts × Σ_e (f_e × p_e)
  where f_e = fraction of tokens to expert e, p_e = mean gate prob
```

**Hyperparameters:** `num_experts=8`, `top_k=2`, `aux_loss_coef=0.01`

### Physics-Informed Loss (`physics_loss.py`)

```
L_total = L_mse + α·L_cb + β·L_dt + L_aux(MoE)

L_cb  = ‖ NEE_pred − (RECO_pred − GPP_pred) ‖²        α = 0.1
L_dt  = ‖ ReLU(NEE_pred) ‖²  when SW_IN > 50 W/m²    β = 0.05
```

---

## Training options

```bash
python train_moe.py [OPTIONS]

  --data_dir PATH          Real CarbonSense DB (optional; uses synthetic if absent)
  --experiment VARIANT     One of: baseline_mse, moe_only, physics_only, full
  --run_all_ablations      Run all 4 variants sequentially
  --epochs N               Training epochs (default: 10)
  --batch_size N           Batch size (default: 32)
  --num_synthetic N        Synthetic samples when no DB (default: 2000)
  --latent_dim N           Latent space dimension (default: 64)
  --num_heads N            Attention heads (default: 4)
  --num_experts N          Number of MoE experts (default: 8)
  --top_k N                Experts activated per token (default: 2)
  --layers STR             Layer string e.g. 'wcswcs' (default: wcswcs)
  --lr FLOAT               Learning rate (default: 3e-4)
  --device cpu|cuda|auto   Device (default: cpu)
  --output_dir PATH        Where to save checkpoints + results (default: outputs/)
```

---

## Outputs

After running `train_moe.py` + `evaluate.py`:

| File | Description |
|---|---|
| `outputs/all_results.json` | NSE / RMSE for all variants and biomes |
| `outputs/*_best.pt` | Model checkpoints |
| `outputs/plots/dashboard.png` | Six-panel summary figure |
| `outputs/plots/overall_nse.png` | Grouped bar chart |
| `outputs/plots/biome_nse_heatmap.png` | Biome × Variant heat-map |
| `outputs/plots/biome_radar.png` | Radar chart (baseline vs full) |
| `outputs/plots/expert_utilisation.png` | Expert routing fractions |
| `outputs/plots/physics_adherence.png` | Carbon balance residuals |
| `outputs/plots/scatter_nee.png` | Pred vs observed NEE |
| `outputs/plots/loss_curves.png` | Training loss curves |

---

## Dataset

Real experiments use **CarbonSense** (Jiang et al., ICLR 2025):
- 385 global eddy covariance flux towers
- >20 M half-hourly measurements
- Format: SQLite (`carbonsense_v2.sql`)

The code automatically falls back to a **synthetic dataset** if no `.sql` file is found.
The synthetic generator (`synthetic_dataset.py`) produces physically plausible
NEE / GPP / RECO time series with seasonal + diurnal structure per biome,
so the physics loss has real meaning even in the demo mode.

---

## Installation

```bash
# Minimal (no GPU)
pip install torch einops numpy pandas tqdm Pillow
pip install -e .

# Full (with plotting)
pip install -r requirements.txt
pip install -e .
```

---

## References

```
[1] Moffat et al. (2024). EcoPerceiver. arXiv:2406.04940. ICLR 2025.
[2] Jiang et al. (2025). CarbonSense. ICLR 2025.
[3] Shazeer et al. (2017). Outrageously Large Neural Networks (MoE). ICLR 2017.
[4] Fedus et al. (2022). Switch Transformers. JMLR 2022.
[5] Reichstein et al. (2019). Deep learning for Earth system science. Nature.
[6] Raissi et al. (2019). Physics-informed neural networks. J. Comput. Phys.
[7] Friedlingstein et al. (2024). Global Carbon Budget 2024. ESSD.
```

## License

CC-BY 4.0 — builds on EcoPerceiver (same license).


## AI Lab Video Support

- Ready-to-read 7–8 minute demo script: `AI_LAB_VIDEO_SCRIPT.md`
- Includes synthetic-data commands for generating outputs when real SQL data is unavailable.
- Evaluation output explanation: `EVAL_PLOTS_AND_RESULTS_GUIDE.md`
