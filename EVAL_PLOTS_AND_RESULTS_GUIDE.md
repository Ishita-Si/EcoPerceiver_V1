# Evaluation Plots and `outputs/all_results.json` — Quick Explanation

This guide explains **what each evaluation plot means** and **how to read the JSON file** produced by `train_moe.py`.

---

## 1) Where the outputs come from

After training, run:

```bash
python evaluate.py --results outputs/all_results.json --output_dir eval_plots
```

The script reads metrics from `outputs/all_results.json` and writes PNG plots to `eval_plots/` (or your chosen output folder).

---

## 2) Meaning of each plot

### `overall_nse.png`
- Compares **NSE** for each target (`NEE`, `GPP_DT`, `RECO_DT`) across ablation variants.
- Higher NSE is better.
  - `1.0`: perfect prediction
  - `0.0`: same as predicting the mean
  - `< 0`: worse than mean baseline

### `biome_nse_heatmap.png`
- Heatmap of **NEE NSE per biome** (`CRO`, `DBF`, `ENF`, etc.) for each variant.
- Good for showing specialization across ecosystem types.
- Green = better; red = worse.

### `expert_utilisation.png`
- Shows how often MoE experts are selected (token routing fraction).
- Generated for MoE variants (`moe_only`, `full`).
- Horizontal dashed line indicates uniform routing (ideal load balancing reference).

### `scatter_nee.png`
- Predicted vs observed NEE scatter by variant.
- Points close to the 1:1 diagonal are better.
- In this repository, this plot is an **illustrative reconstruction** based on reported NSE, not a raw saved prediction dump.

### `physics_adherence.png`
- Focuses on physical consistency with carbon balance:
  - residual = `NEE - (RECO - GPP)`
- Lower absolute residual is better.
- Physics-enabled variants are expected to show tighter residual distributions.
- In this repository, this figure is also **illustrative**, built from metric-based synthetic residuals.

### `loss_curves.png`
- Training loss vs epoch for each variant.
- Useful for convergence and stability checks.

### `biome_radar.png`
- Radar comparison of per-biome NEE NSE between `baseline_mse` and `full`.
- Shows where the full model gains or loses by biome.

### `dashboard.png`
- One summary figure combining multiple views:
  - overall NSE, biome heatmap, physics residuals, loss curves, expert usage, and NEE scatter.
- Good for report/presentation overview.

---

## 3) Structure of `outputs/all_results.json`

Top-level keys are the experiment variants:

- `baseline_mse`
- `moe_only`
- `physics_only`
- `full`

Each variant usually contains:

- `test_metrics`: dictionary with overall metrics
- `biome_nse_NEE`: per-biome NEE NSE map
- `elapsed_s`: total runtime for that variant
- `history`: per-epoch training logs

### `test_metrics` fields

Common keys:
- `nse_NEE`, `rmse_NEE`
- `nse_GPP_DT`, `rmse_GPP_DT`
- `nse_RECO_DT`, `rmse_RECO_DT`

Interpretation:
- **NSE higher is better**
- **RMSE lower is better**

### `history` fields (per epoch)

Each entry has:
- `epoch`
- `loss`
- `mse`
- optionally `carbon_balance`, `daytime_sign` (for physics-loss training)
- `val_nse_NEE`

This is what powers `loss_curves.png` and supports training diagnostics in your report.

---

## 4) Suggested explanation line for viva/report

> "`all_results.json` stores numeric metrics and epoch histories for each ablation, while `evaluate.py` converts those into comparative visualizations to analyze overall accuracy, biome-wise generalization, MoE behavior, and physics consistency."

