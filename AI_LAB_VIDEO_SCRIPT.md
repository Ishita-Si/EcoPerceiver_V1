# AI Lab Submission Video Script (7–8 Minutes)

Use this as a **ready-to-read narration** while screen-recording your terminal, plots, and code.

---

## 0:00–0:35 — Opening

Hello everyone. My name is Ishita Singh, and this is my AI Lab project submission:
**EcoPerceiverMoE — Ecosystem-Specialized Sparse Mixture-of-Experts for Physics-Informed Carbon Flux Estimation**.

In this project, I enhanced EcoPerceiver with two key ideas:
1. **Sparse Mixture of Experts**, so the model can specialize for different ecosystem types like wetlands, forests, and croplands.
2. **Physics-informed loss**, so predictions respect carbon-cycle constraints instead of only minimizing MSE.

---

## 0:35–1:30 — Problem Statement

The core problem is carbon flux prediction: estimating **NEE, GPP, and RECO** from ecosystem observations.

These are critical climate variables:
- **GPP** is photosynthesis uptake,
- **RECO** is respiration release,
- **NEE** is net exchange.

Physically, they follow a conservation identity:
**NEE = RECO − GPP**.

Many ML models can fit data, but they may violate this physical relation. Also, ecosystems behave differently, so one homogeneous feed-forward network may underperform across diverse biomes.

---

## 1:30–2:30 — What I Changed in the Model

I made two architectural contributions:

### A) Sparse MoE feed-forward block
Inside self-attention layers, dense FFN is replaced with a **gated top-k experts module**.
- Number of experts: 8
- Active experts per token: top-2
- Includes load-balancing auxiliary loss

This allows latent tokens from different ecosystem regimes to route to different experts.

### B) Physics-informed loss
Total loss combines:
- MSE,
- Carbon-balance penalty enforcing **NEE ≈ RECO − GPP**,
- Daytime-sign penalty encouraging sink behavior when shortwave radiation is high.

So the model is trained to be both accurate and physically plausible.

---

## 2:30–3:20 — Ablation Design

I run four ablations:
1. **baseline_mse**: no MoE, no physics loss
2. **moe_only**: MoE enabled, MSE only
3. **physics_only**: standard FFN, physics loss enabled
4. **full**: both MoE and physics loss

This isolates the impact of each contribution and validates that the combined model gives the best overall behavior.

---

## 3:20–4:25 — Synthetic Data Mode (Important for Demo)

Since real CarbonSense SQL data may not be available locally, this project includes a **synthetic dataset fallback**.

Synthetic generation is physically motivated:
- seasonality and diurnal cycles,
- biome-specific amplitudes,
- non-negative GPP and RECO,
- NEE derived from RECO and GPP with noise,
- realistic missing-data masking.

So even without real data, we can train and evaluate all ablations in a realistic demo pipeline.

---

## 4:25–5:40 — Live Terminal Demo (Read while running)

Now I will run the project end-to-end with synthetic data.

### Step 1 — Install
```bash
pip install -r requirements.txt
pip install -e .
```

### Step 2 — Run all ablations quickly for demo
```bash
python train_moe.py --run_all_ablations --epochs 6 --batch_size 16 --num_synthetic 1200 --output_dir outputs/
```

If running time is limited, use a faster version:
```bash
python train_moe.py --run_all_ablations --epochs 3 --batch_size 16 --num_synthetic 600 --output_dir outputs/
```

### Step 3 — Generate evaluation plots
```bash
python evaluate.py --results outputs/all_results.json --output_dir eval_plots
```

### Step 4 — Inspect expert utilization
```bash
python inspect_moe.py --checkpoint outputs/full_best.pt --output_dir eval_plots
```

---

## 5:40–6:50 — Show Outputs

Now I show the generated artifacts:
- `outputs/all_results.json` for metrics,
- model checkpoints for each ablation,
- plots such as:
  - overall NSE comparison,
  - biome heatmap,
  - radar chart,
  - expert utilization,
  - physics adherence,
  - NEE scatter,
  - loss curves,
  - dashboard.

Then highlight trend:
- baseline gives reference,
- moe_only improves specialization,
- physics_only improves physical consistency,
- full model combines both strengths.

---

## 6:50–7:40 — Submission Checklist + Closing

For AI Lab submission, I provide:
1. **Project zip file** with complete runnable code,
2. **This video demonstration**,
3. **Report** documenting methodology, architecture, experiments, and conclusions.

In conclusion, EcoPerceiverMoE demonstrates how combining **conditional computation** and **physics-based inductive bias** improves carbon flux modeling robustness, especially across heterogeneous ecosystems.

Thank you.

---

## Quick presenter tips (optional)

- Keep terminal font large and zoom in on final plots.
- While results print, narrate what each ablation means.
- End by opening `outputs/all_results.json` and one summary plot.
- If asked why synthetic data is acceptable: explain it is for functional demo and ablation mechanics; real-data compatibility remains intact when SQL is available.
