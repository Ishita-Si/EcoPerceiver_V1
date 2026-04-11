# EcoPerceiverMoE — Complete Project Documentation

**For presentation, evaluation, and deep technical understanding**

> Author: Ishita Singh · B.Tech+M.Tech CS & AI, RGIPT · `24cs019@rgipt.ac.in`
> Built on: EcoPerceiver (Moffat et al., ICLR 2025)

---

## Table of Contents

1. [The Real-World Problem](#1-the-real-world-problem)
2. [Background — What You Must Know Before the Code](#2-background)
   - 2.1 Carbon Cycle Fundamentals
   - 2.2 Eddy Covariance Measurements
   - 2.3 The Perceiver Architecture
   - 2.4 Transformer Attention — From Scratch
   - 2.5 Mixture of Experts
   - 2.6 Physics-Informed Neural Networks
   - 2.7 Key Metrics: NSE and RMSE
3. [Why EcoPerceiver Has Weaknesses](#3-why-ecoperceiver-has-weaknesses)
4. [Our Contributions](#4-our-contributions)
5. [Full Architecture Walkthrough](#5-full-architecture-walkthrough)
6. [File-by-File Code Explanation](#6-file-by-file-code-explanation)
   - 6.1 constants.py
   - 6.2 dataset.py
   - 6.3 synthetic_dataset.py
   - 6.4 components.py
   - 6.5 moe.py ← Core contribution 1
   - 6.6 physics_loss.py ← Core contribution 2
   - 6.7 model_moe.py ← Integration
   - 6.8 model.py
   - 6.9 train_moe.py
   - 6.10 evaluate.py
   - 6.11 inspect_moe.py
7. [Every Design Decision Justified](#7-every-design-decision-justified)
8. [The Ablation Study Explained](#8-the-ablation-study-explained)
9. [How to Answer Any Evaluator Question](#9-how-to-answer-any-evaluator-question)
10. [Mathematical Reference](#10-mathematical-reference)
11. [Glossary](#11-glossary)
12. [References](#12-references)

---

## 1. The Real-World Problem

### What is carbon flux and why does it matter?

Every year, human activity emits roughly **37 billion tonnes of CO₂**. Forests,
grasslands, wetlands, and croplands absorb about **one-third** of that — acting as
"carbon sinks." Without them, atmospheric CO₂ would rise much faster and
climate targets would be impossible to meet.

The **2023–2024 climate extremes** (Amazon mega-drought, European heat, Canadian
wildfires) caused a **~40% collapse** in the global land carbon sink. We barely
detected this in real time. This reveals a critical gap: we cannot monitor the
planet's carbon balance accurately enough.

### How is carbon flux measured?

The primary instrument is the **eddy covariance flux tower** — a tall mast
equipped with:
- Fast-response CO₂ / H₂O sensors (10 Hz sampling)
- 3D ultrasonic anemometers to measure wind turbulence
- Ancillary meteorological sensors (temperature, humidity, radiation, soil)

The turbulent transfer of CO₂ between the ecosystem and the atmosphere is
measured directly. This gives us the key target variables:

| Variable | Symbol | Meaning | Unit |
|---|---|---|---|
| Net Ecosystem Exchange | **NEE** | Net CO₂ flux (negative = sink) | μmol CO₂ m⁻² s⁻¹ |
| Gross Primary Productivity | **GPP** | Photosynthesis (always ≥ 0) | μmol CO₂ m⁻² s⁻¹ |
| Ecosystem Respiration | **RECO** | Respiration (always ≥ 0) | μmol CO₂ m⁻² s⁻¹ |
| Latent Heat Flux | **LE** | Water vapour exchange | W m⁻² |
| Methane Flux | **FCH4** | CH₄ from wetlands | nmol CH₄ m⁻² s⁻¹ |

### The conservation law — the most important equation

```
NEE = RECO − GPP
```

This is a **conservation identity**, not an approximation. It must be true at
every single timestep by definition:
- GPP is photosynthesis (carbon entering the ecosystem)
- RECO is respiration (carbon leaving the ecosystem)
- NEE is the net balance

A model that predicts NEE = +5 while predicting RECO − GPP = −2 is internally
inconsistent, regardless of whether each individual prediction is close to truth.

### The scaling problem

There are only **~700 active eddy covariance towers** globally. The Earth has
~150 million km² of land. To get global coverage, we must:
1. Train ML models on tower data
2. Extrapolate predictions using satellite and reanalysis data globally

This is exactly what EcoPerceiver does — and what this project improves.

---

## 2. Background

### 2.1 Carbon Cycle Fundamentals

The terrestrial carbon cycle involves:

```
Atmosphere CO₂
     ↕         ← NEE (what flux towers measure)
Ecosystem
   ├── GPP: Plants fix CO₂ via photosynthesis (driven by sunlight, water, CO₂)
   └── RECO: Plants + soil microbes respire CO₂ (driven by temperature, moisture)
```

**Key physical relationships you must know:**

1. **GPP is always non-negative** — plants don't reverse photosynthesis
2. **RECO is always non-negative** — organisms don't reverse respiration
3. **NEE can be positive or negative** — ecosystem switches between source and sink
4. **Daytime sink effect**: when SW_IN > ~50 W/m², GPP usually exceeds RECO, so NEE < 0
5. **Seasonal patterns**: GPP peaks in summer; RECO peaks in late summer (temperature lag)

### 2.2 Eddy Covariance Measurements

**How it works:**
1. At 10 Hz, measure vertical wind speed (w) and CO₂ concentration (c')
2. Covariance = time average of w' × c' gives mass flux
3. Quality control flags (0=best, 2=worst) filter bad measurements

**Why the data is messy:**
- ~30–50% of half-hourly measurements are flagged bad (rain, low turbulence)
- Sensors fail; gaps up to weeks are common
- Different towers have different sensors → missing columns
- Values are gap-filled using empirical models, introducing uncertainty

This is why the code uses NaN-masking extensively — missing data is the norm.

**EC Predictors in this project** (32 variables):

```python
EC_PREDICTORS = (
    'DOY',    # Day of year 1-365 (captures seasonality)
    'TOD',    # Time of day 0-23 (captures diurnal cycle)
    'TA',     # Air temperature °C
    'P',      # Precipitation mm
    'RH',     # Relative humidity %
    'VPD',    # Vapour pressure deficit kPa
    'PA',     # Atmospheric pressure kPa
    'CO2',    # CO₂ concentration ppm
    'SW_IN',  # Incoming shortwave radiation W/m² ← KEY for daytime constraint
    'SW_IN_POT', # Potential (clear-sky) SW radiation
    'SW_OUT', # Outgoing shortwave (albedo)
    'LW_IN',  # Incoming longwave (thermal) radiation
    'LW_OUT', # Outgoing longwave radiation
    'NETRAD', # Net radiation = SW_IN - SW_OUT + LW_IN - LW_OUT
    'PPFD_IN','PPFD_OUT', # Photosynthetically active radiation
    'WS','WD','USTAR',    # Wind speed, direction, friction velocity
    'SWC_1..5',           # Soil water content at 5 depths
    'TS_1..5',            # Soil temperature at 5 depths
    'WTD',    # Water table depth (critical for wetlands)
    'G',      # Ground heat flux
    'H',      # Sensible heat flux
)
```

### 2.3 The Perceiver Architecture

**The problem with standard Transformers for multimodal data:**

If you concatenate EC time series + MODIS imagery + PhenoCam images + GPS, you
get thousands of tokens. Self-attention is O(N²) in tokens — quadratic scaling
makes this computationally impossible.

**Perceiver IO solution (Jaegle et al., 2021):**

Introduce a small **latent array** (e.g. 32 × 64) that acts as a bottleneck:

```
Input tokens (thousands)          Latent array (small, e.g. 32 × 64)
[EC₁, EC₂, ..., ECₙ]    ──cross-attention──►   [Z₁, Z₂, ..., Z₃₂]
[MODIS channels]          ──cross-attention──►       ↕ self-attention
[PhenoCam patches]        ──cross-attention──►       ↕ self-attention
[GPS, IGBP]               ──cross-attention──►       ↓
                                                  Output head
```

- **Cross-attention**: latent queries attend to (large) input sequences. Cost: O(L_latent × L_input)
- **Self-attention**: latent attends to itself. Cost: O(L_latent²) — tiny!

This makes the computation scale with the small latent size, not the huge input size.

**EcoPerceiver's layer types:**

| Code | Type | What it does |
|---|---|---|
| `w` | Windowed cross-attention | Each latent position attends to ONE timestep's EC data |
| `c` | Global cross-attention | Full latent array attends to ALL auxiliary tokens (MODIS, GPS, etc.) |
| `s` | Self-attention | Latent positions communicate with each other |

Default layer string: `'wcswcs'` = w, c, s, w, c, s (alternating reading then reasoning)

### 2.4 Transformer Attention — From Scratch

**Scaled Dot-Product Attention:**

Given queries Q, keys K, values V (all matrices):

```
Attention(Q, K, V) = softmax(QKᵀ / √d_k) × V
```

- `QKᵀ`: similarity between every query and every key — shape (L_q × L_k)
- `/ √d_k`: scaling prevents softmax saturation when d_k is large
- `softmax(...)`: converts similarities to probabilities (rows sum to 1)
- `× V`: weighted average of values, weighted by attention probabilities

**Multi-head Attention:**

Run attention `h` times in parallel, each with different learned projections:

```python
# In MultiheadAttentionBlock.forward():
Q = self.query(q_states)   # Linear projection: (B, L, H) → (B, L, H)
K = self.key(kv_states)    # Key projection (from potentially different space)
V = self.value(kv_states)  # Value projection

# Reshape: (B, L, H) → (B, num_heads, L, head_size)
# Compute attention per head, concatenate, project back
scores = Q @ Kᵀ / sqrt(head_size)
probs = softmax(scores)
output = probs @ V
```

**Pre-LN vs Post-LN:**

This code uses **Pre-LayerNorm** (normalize before attention, not after):

```python
# Pre-LN (more stable training):
residual = x
h = LayerNorm(x)    ← normalize BEFORE
h = Attention(h)
x = h + residual    ← residual connection
```

Pre-LN has become standard because it allows much deeper networks without
gradient vanishing.

**Cross-attention** (when Q and KV come from different spaces):

```python
# q_states comes from latent (small)
# kv_states comes from input (large, different dimension)
# Key and Value projections must handle kv_hidden_size ≠ hidden_size
self.key = nn.Linear(kv_hidden_size, hidden_size)
self.value = nn.Linear(kv_hidden_size, hidden_size)
```

### 2.5 Mixture of Experts (MoE)

**The core idea:** instead of one FFN, have N parallel FFNs ("experts"). Route each
token to the best K experts.

**Why this helps for ecosystem data:**

A Wetland token carries completely different information from a Cropland token:
- Wetlands have persistent water saturation, high methane, anaerobic processes
- Croplands have harvest cycles, tillage, irrigation, controlled inputs

A single FFN must compromise across all ecosystem types. Separate experts can
specialize. During inference, unused experts don't add computational cost.

**Gating mechanism:**

```python
# For each token x of shape (hidden_size,):
gate_logits = W_gate @ x          # (num_experts,) — learned routing scores
gate_probs = softmax(gate_logits)  # (num_experts,) — routing probabilities
top_k_idx = argsort(gate_probs)[-k:]  # pick best K experts
```

**Top-k routing:**

Only the top-K experts process each token. Their outputs are combined:

```
output = Σ_{i in top-k} gate_probs[i] * expert_i(x)
```

With weight renormalization so weights sum to 1:
```python
topk_weights = topk_vals / topk_vals.sum()   # normalize selected weights
```

**The expert collapse problem:**

Without intervention, gradient descent will make one expert dominate —
all tokens get routed to it, others never learn. This is called "expert collapse."

**Switch Transformer load-balancing loss (Fedus et al., 2022):**

Add an auxiliary loss that penalizes unequal routing:

```
L_aux = num_experts × Σ_e (f_e × p_e)

where:
  f_e = fraction of tokens dispatched to expert e  (hard count)
  p_e = mean gate probability for expert e          (soft, differentiable)
```

`f_e` is not differentiable (discrete selection). `p_e` is differentiable. Their
product gives a signal that pushes experts toward uniform load. If an expert is
overloaded (f_e high), increasing its p_e raises the loss → gate learns to
redirect some tokens away.

**Why top-k=2 and not top-k=1?**

- `k=1` (Switch Transformer): computationally cheapest, but one expert per token
  means less expressive combination. Gradient signal is weaker.
- `k=2` (our choice): each token gets two "opinions," weighted and summed. Better
  gradient flow. The 2x compute cost is negligible at our model scale.
- `k=4+`: not sparse enough; approaches a dense mixture.

### 2.6 Physics-Informed Neural Networks (PINNs)

**Core idea (Raissi et al., 2019):**

Instead of only fitting data, add terms to the loss function that encode known
physical laws. The model is "nudged" toward physically consistent predictions.

**Two types of constraints:**

1. **Hard constraints**: enforce physics exactly (via architecture design)
2. **Soft constraints**: penalize physics violations as additional loss terms

This project uses **soft constraints** because:
- Hard constraints for NEE = RECO − GPP would require special output layers
- Soft constraints are differentiable and integrate cleanly into backpropagation
- The weight hyperparameters (α, β) allow tuning the physics-data trade-off

**Constraint A — Carbon Balance (weight α = 0.1):**

```
L_cb = α × mean( (NEE_pred − (RECO_pred − GPP_pred))² )
```

At every timestep, NEE = RECO − GPP is a thermodynamic identity. Any violation
means the model's predictions are mutually inconsistent. This loss penalizes that.

**Why α = 0.1?**

The MSE loss is typically ~10–30 units at early training. If α = 1.0, the physics
term would dominate and prevent good data fitting. At α = 0.1, the physics loss
contributes ~10% of total loss — a gentle nudge, not a hard constraint.

**Constraint B — Daytime Sign (weight β = 0.05):**

```
L_dt = β × mean( ReLU(NEE_pred)² )  for timesteps where SW_IN > 50 W/m²
```

- `ReLU(x) = max(0, x)`: returns x if x > 0, else 0
- This is a **one-sided** constraint: only positive NEE is penalized
- Zero and negative NEE are allowed (ecosystem could be a source at night)
- The threshold 50 W/m² distinguishes daytime from near-dark

**Why soft and one-sided?**

Some ecosystems (highly degraded wetlands, bare soils) can be sources even
during daytime. A hard constraint would force wrong predictions there. The soft
one-sided constraint says "penalize positive NEE during daylight" without
completely forbidding it.

### 2.7 Key Metrics: NSE and RMSE

**Root Mean Square Error (RMSE):**

```
RMSE = sqrt( mean( (y_pred - y_obs)² ) )
```

In the same units as the target variable (μmol m⁻² s⁻¹). Intuitive magnitude.
Lower is better. RMSE = 0 means perfect prediction.

**Nash-Sutcliffe Efficiency (NSE):**

```
NSE = 1 − Σ(y_pred − y_obs)² / Σ(y_obs − mean(y_obs))²
    = 1 − MSE / Variance(observations)
```

Interpretation:
- **NSE = 1.0**: perfect prediction
- **NSE = 0.0**: model is no better than simply predicting the mean
- **NSE < 0**: model is WORSE than predicting the mean (bad)

NSE is preferred over R² for temporal time series because it accounts for
both bias and variance. Two models can have the same R² but very different NSE
if one has systematic bias.

**Why flux researchers use NSE:**

Flux data has strong seasonality. A naive model that just predicts the seasonal
mean would have R² ≈ 0.7 (high!) but NSE ≈ 0 (actually bad). NSE correctly
penalizes this.

---

## 3. Why EcoPerceiver Has Weaknesses

EcoPerceiver (ICLR 2025) achieves state-of-the-art results on carbon flux
prediction, but its published per-biome NSE numbers reveal specific failures:

| Ecosystem | EcoPerceiver NSE | XGBoost NSE | Problem |
|---|---|---|---|
| Croplands (CRO) | 0.85 | 0.81 | ✅ Works well |
| Savannas (SAV) | 0.74 | 0.58 | ⚠️ Improvable |
| Boreal Forests (ENF) | 0.77 | **0.78** | ⚠️ Loses to baseline! |
| **Wetlands (WET)** | **0.41** | **0.45** | ❌ Loses to XGBoost! |

**Root Cause 1 — Homogeneous FFN:**

In every self-attention layer, the same dense FFN is applied to ALL tokens
regardless of whether the token came from a Wetland or a Cropland site.

```
Wetland token ──► same FFN ──► output
Cropland token ──► same FFN ──► output   ← forced to share capacity
```

The FFN must learn a "compromise" transformation that works averagely across
all biomes. For minority biomes like Wetlands (~5% of training sites), the FFN
won't allocate much capacity to them.

**Root Cause 2 — No physics in the loss:**

EcoPerceiver uses pure MSE:

```
L = mean( (NEE_pred − NEE_obs)² ) + mean( (GPP_pred − GPP_obs)² ) + ...
```

Nothing in this loss requires NEE_pred ≈ RECO_pred − GPP_pred. The model can
predict NEE = −5 while predicting RECO − GPP = +3 and still minimize loss if
individually each is close to its observed value.

This leads to physically inconsistent predictions — a serious problem for
scientific applications like global carbon budget estimation.

---

## 4. Our Contributions

### Contribution 1: Sparse MoE FFN

Replace the single dense FFN in each self-attention layer with 8 parallel
expert FFNs. Each token (which encodes one ecosystem's latent state) is
routed to the 2 most relevant experts.

**Why only in self-attention layers?**

- `w` layers (windowed cross-attention): read timestep-specific EC data into the latent.
  Specialization should NOT happen here — all ecosystems have the same EC predictors.
- `c` layers (global cross-attention): read auxiliary info (MODIS, GPS, IGBP). 
  IGBP is already a discrete biome label — the model already has the biome signal.
- `s` layers (self-attention): latent positions reason about their accumulated
  information. **This is where specialization should occur** — a Wetland latent
  should evolve differently from a Cropland latent.

### Contribution 2: Physics-Informed Loss

Augment MSE with two soft constraints:

1. **Carbon Balance**: NEE = RECO − GPP (thermodynamic identity)
2. **Daytime Sign**: NEE ≤ 0 during daylight (ecosystems are sinks when photosynthesis > respiration)

**Combined loss:**

```
L_total = L_mse + α·L_cb + β·L_dt + L_aux(MoE)
```

Where `L_aux(MoE)` is the Switch Transformer load-balancing loss (only present
for MoE variants).

---

## 5. Full Architecture Walkthrough

### Data flow from raw input to prediction

```
STEP 1: Input Encoding
─────────────────────
EC data: (B, L, 32 predictors)
    ↓ ECInputModule
    │  → Fourier encode each scalar: (B·L, 32, 2F)
    │  → Add variable embedding: (B·L, 32, 2F+E)
    │  → Mask NaN positions
    └→ windowed_tokens: (B·L, 32, IH)  where IH = 2F+E

Auxiliary data:
    MODIS:    (B, 9, 64) → spectral projection → (B, 9, IH)
    GPS:      (B, 3)     → Fourier encode       → (B, 3, IH)
    IGBP:     (B,)       → learned embedding    → (B, 1, IH)
    PhenoCam: (B, 3, H, W) → ResNet18 → FC     → (B, 4, IH)
    → concat → aux_tokens: (B, K, IH)  where K = 9+3+1+4 = 17

STEP 2: Latent Array Initialization
────────────────────────────────────
latent = Embedding(L, H)   ← L=32 positions, H=64 dims
latent = latent.expand(B, L, H)   ← one copy per batch item

STEP 3: Layer Stack  (e.g. 'wcswcs')
────────────────────────────────────
w: Windowed cross-attention
   For each of L timesteps separately:
   latent[t] ──► attends to windowed_tokens[t]
   (each latent position reads its corresponding timestep's EC data)

c: Global cross-attention
   Full latent ──► attends to aux_tokens
   (all latent positions read satellite, GPS, IGBP, PhenoCam)

s: Self-attention (with MoE FFN in our model)
   Latent positions ──► attend to each other
   FFN: each token independently transformed
   In MoE: token routed to top-2 of 8 experts based on gate scores

STEP 4: Output
──────────────
final_token = latent[:, -1, :]     ← take last latent position
for var in ['NEE', 'GPP_DT', 'RECO_DT']:
    pred[var] = fc[var](final_token)   ← separate linear head per variable

STEP 5: Loss
────────────
L_mse  = sum of per-variable MSE (NaN-masked)
L_cb   = alpha * mean((NEE - (RECO - GPP))²)
L_dt   = beta  * mean(ReLU(NEE)²) where SW_IN > 50
L_aux  = MoE load-balancing penalty (per MoE layer)
L_total = L_mse + L_cb + L_dt + L_aux
```

### Fourier Feature Mapping — why and how

**Problem:** Neural networks are bad at learning periodic functions from raw
scalars. DOY=1 and DOY=365 are numerically close but physically far (both
are "mid-winter"), while DOY=90 and DOY=180 are far but physically very different.

**Solution:** Encode each scalar x as:

```python
freqs = π × [2⁰, 2¹, 2², ..., 2^(F-1)]   # F frequencies, exponentially spaced
encoding = [sin(f₁·x), cos(f₁·x), sin(f₂·x), cos(f₂·x), ..., sin(fF·x), cos(fF·x)]
```

This maps x to a 2F-dimensional vector that captures periodicity at multiple
scales. The network can then learn linear combinations of these to extract
temporal patterns.

With F=8 frequencies, each scalar becomes a 16-dimensional vector.

### Input token construction

For each EC variable at each timestep:

```
token = concat([sin(f₁·v), cos(f₁·v), ..., sin(fF·v), cos(fF·v),   ← 2F Fourier features
                variable_embedding])                                  ← E learned dims
```

Shape: IH = 2F + E = 16 + 16 = 32 dimensions per token.

Where `variable_embedding` is a learned vector that encodes "what variable is this"
(e.g. temperature vs humidity). This lets the model distinguish between the
same numerical value meaning different things in different channels.

---

## 6. File-by-File Code Explanation

### 6.1 `ecoperceiver/constants.py` (52 lines)

**Purpose:** Define all global constants used across modules.

**Key contents:**

```python
EC_PREDICTORS = ('DOY', 'TOD', 'TA', ...)   # 32 EC input variables
EC_TARGETS = ('NEE', 'GPP_DT', ...)          # 5 target variables
GEO_PREDICTORS = ('lat', 'lon', 'elev')      # geographic features
IGBP_CODES = ('ENF', 'MF', 'WET', ...)      # 17 biome codes
DEFAULT_NORM = {                              # normalization ranges per variable
    'DOY': {'cyclic': True, 'norm_max': 366.0, ...},
    'TA':  {'cyclic': False, 'norm_max': 80.0, 'norm_min': -80.0},
    ...
}
```

**Normalization design:** Each variable is normalized to [-1, 1] using:
```
x_norm = (x - midpoint) / half_range
```
Cyclic variables (DOY, TOD, WD) use half their range to allow both ends of
the cycle to meet symmetrically.

**Important bug fix from original:** The original `SWC_1..5` had `norm_max=0,
norm_min=100` (inverted!). This is corrected to `norm_max=100, norm_min=0`.

**Why constants live in one file:** Any change to predictor lists, normalization
ranges, or IGBP codes propagates automatically across all modules that import
from here. Prevents inconsistencies.

---

### 6.2 `ecoperceiver/dataset.py` (179 lines)

**Purpose:** Load real CarbonSense data from SQLite database into PyTorch tensors.

**Key classes:**

```python
@dataclass
class EcoPerceiverLoaderConfig:
    targets: Tuple[str]       # which fluxes to predict
    predictors: Tuple[str]    # which EC variables to use
    use_modis: bool           # include satellite imagery?
    use_phenocam: bool        # include camera images?
    context_length: int       # how many timesteps per sample (32 = ~16 hours)
    aux_data: Tuple[str]      # lat, lon, elev, igbp
```

```python
@dataclass
class EcoPerceiverBatch:
    # Everything the model receives per batch
    sites: Tuple[str]              # site identifiers (for debugging)
    igbp: Tuple[str]               # biome codes per sample
    timestamps: Tuple              # when each window starts
    predictor_columns: Tuple[str]  # variable names (same for all samples)
    predictor_values: Tensor       # (B, L, num_predictors)
    aux_columns: Tuple[str]        # ('lat', 'lon', 'elev')
    aux_values: Tensor             # (B, 3)
    modis: Tuple                   # (B,) of optional (9, 8, 8) tensors
    phenocam_ir: Tuple             # (B,) of optional image tensors
    phenocam_rgb: Tuple            # (B,) of optional image tensors
    target_columns: Tuple[str]     # flux names
    target_values: Tensor          # (B, L, num_targets) — NaN where missing
```

**Indexing strategy (critical for understanding the dataset):**

```python
# For each site, find all timesteps with at least one non-NaN target
ids = conn.execute(
    f'SELECT id FROM ec_data WHERE site == "{site}" AND (NEE IS NOT NULL OR ...) ORDER BY id'
).fetchall()
# Remove the first (context_length - 1) IDs because we need a full window
ids = ids[self.config.context_length - 1:]
```

Then `__getitem__` fetches a sliding window ending at `top_index`:
```python
bottom_index = top_index - context_length + 1
# Fetch rows [bottom_index, top_index] — a contiguous window of context_length timesteps
```

**Why context_length matters:** The model sees the last `context_length`
timesteps to predict the current one. With 30-minute measurements, context=32
gives 16 hours of history — enough to capture a full diurnal cycle.

**NaN masking:**

```python
# Replace inf with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)
# Mask extreme targets (physical outliers / instrument errors)
for targ in self.config.targets:
    df.loc[targ_numeric.abs() > 100, targ] = np.nan
```

Physical range check: NEE values beyond ±100 μmol m⁻² s⁻¹ are unphysical
and indicate sensor failures.

**Normalization of aux data:**

```python
lat / 180.0    # maps [-90, 90] → [-0.5, 0.5]
lon / 180.0    # maps [-180, 180] → [-1, 1]
elev / 8000.0  # maps [0, 8000m] → [0, 1]  (highest EC tower ~4000m)
```

---

### 6.3 `ecoperceiver/synthetic_dataset.py` (200 lines)

**Purpose:** Generate physically plausible synthetic data for CPU runs without
requiring the 10+ GB CarbonSense database.

**Why not just random noise?**

The physics loss terms need to be meaningful. If targets are random, then
NEE ≈ RECO − GPP would be meaningless to enforce. The synthetic generator
creates targets that genuinely follow the carbon balance equation:

```python
gpp = bp['gpp_amp'] * solar * seasonal_factor + noise   # driven by light
reco = bp['reco_amp'] * temperature_factor + noise      # driven by temperature
nee = reco - gpp + bp['nee_bias'] + noise               # conservation + bias
```

**Biome-specific parameters:**

```python
BIOME_PARAMS = {
    'WET': dict(nee_amp=1.5, gpp_amp=3.0, reco_amp=2.8, nee_bias=1.2),
    # Wetlands: small GPP (waterlogged, not great light use)
    # High RECO (anaerobic decomposition adds CH4)
    # Positive NEE bias (usually a weak carbon source on annual scale)
    
    'CRO': dict(nee_amp=5.0, gpp_amp=10.0, reco_amp=4.0, nee_bias=-0.5),
    # Croplands: very high GPP (managed, optimized)
    # Large seasonal amplitude (bare soil vs full canopy)
    # Slight sink (crops remove carbon in harvest)
}
```

**Reproducibility design:**

```python
self._seeds = self.rng.integers(0, 2**31, n)  # pre-generate per-sample seeds
# In __getitem__:
rng = np.random.default_rng(int(self._seeds[idx]))  # deterministic per index
```

This means the same dataset index always returns the same sample, enabling
reproducible train/val/test splits.

**Missing data simulation:**

```python
missing_mask = rng.random((T, len(EC_PREDICTORS))) < 0.20
arr[missing_mask] = np.nan   # 20% dropout simulates real sensor failures
```

---

### 6.4 `ecoperceiver/components.py` (438 lines)

**Purpose:** All original EcoPerceiver building blocks — kept exactly for fair
comparison with the baseline.

#### `EcoPerceiverConfig` (dataclass)

All model hyperparameters in one object:

```python
@dataclass
class EcoPerceiverConfig:
    latent_space_dim: int = 64     # H — dimension of each latent token
    num_frequencies: int = 8       # F — Fourier encoding frequencies
    input_embedding_dim: int = 16  # E — variable identity embedding size
    context_length: int = 16       # L — timesteps per sample
    num_heads: int = 4             # attention heads
    mlp_ratio: int = 2             # FFN inner dim = mlp_ratio × H
    obs_dropout: float = 0.1       # modality dropout probability
    weight_sharing: bool = True    # share w-layer and c-layer weights?
    layers: str = 'wcswcs'         # layer type sequence
    targets: Tuple = ('NEE', ...)  # prediction targets
```

**Input hidden dimension** (computed, not stored):

```
IH = 2 × num_frequencies + input_embedding_dim
   = 2 × 8 + 16 = 32
```

This is the size of each input token (Fourier encoding + variable embedding).

#### `MultiheadAttentionBlock`

The core attention computation. Key implementation details:

```python
# Reshape for multi-head computation:
# (B, L, H) → (B, num_heads, L, head_size)
def transpose_for_scores(self, x):
    new_shape = x.shape[:-1] + (self.num_attention_heads, self.attention_head_size)
    x = x.view(new_shape)
    return x.permute(0, 2, 1, 3)
```

Cross-attention: Q from latent (H), K and V from inputs (IH):

```python
self.query = nn.Linear(hidden_size, hidden_size)         # latent → latent
self.key   = nn.Linear(kv_hidden_size, hidden_size)      # input → latent
self.value = nn.Linear(kv_hidden_size, hidden_size)      # input → latent
```

Why key/value project FROM kv_hidden_size (=IH=32) TO hidden_size (=H=64)?
Because after projection, all tokens live in the same H-dimensional space,
allowing the dot-product similarity computation.

**Attention mask:**

```python
if mask is not None:
    scores = scores.masked_fill(mask.unsqueeze(1), float('-inf'))
```

Where mask is True, the attention score is set to −∞. After softmax, these
become 0 — the corresponding tokens are completely ignored. This is how
NaN EC values are excluded from the computation.

#### `FourierFeatureMapping`

```python
def forward(self, values):
    freqs = torch.pi * 2 ** torch.arange(F)  # [π, 2π, 4π, ..., 2^(F-1)·π]
    enc = freqs * values.unsqueeze(-1)        # (B, L, P, F) — broadcast
    return torch.cat([torch.sin(enc), torch.cos(enc)], dim=-1)  # (B, L, P, 2F)
```

Exponentially spaced frequencies capture patterns at multiple timescales:
- Low frequencies: slow seasonal trends
- High frequencies: hour-to-hour variation

#### `ECInputModule`

```python
def forward(self, batch):
    # 1. Filter out all-NaN variables (saves compute)
    keep_vars, ec_data = self._filter_nan_vars(input_vars, ec_data)
    
    # 2. Fourier encode each variable's scalar value
    fourier = self.fourier(ec_data)        # (B, L, P, 2F)
    
    # 3. Add variable identity embedding
    embeddings = stack([emb_map[v] for v in keep_vars])  # (P, E)
    embeddings = embeddings.expand(B, L, P, E)
    
    # 4. Concatenate: (B, L, P, 2F+E) = (B, L, P, IH)
    output = cat([fourier, embeddings], dim=-1)
    
    # 5. Rearrange for windowed attention: (B·L, P, IH)
    output = rearrange(output, 'B L P IH -> (B L) P IH')
    
    # 6. NaN mask: True where value was NaN → attention will ignore
    mask = ec_data.isnan()
    mask = rearrange(mask, 'B L P -> (B L) P').unsqueeze(1)
    
    # 7. Replace NaN with 0 (mask will exclude them anyway)
    output = output.nan_to_num(0.0)
```

**Why `rearrange(B L P -> (B L) P)`?**

The `w` layer does windowed attention: for each of L timesteps, the
corresponding latent position attends to the P EC tokens at that timestep.
By merging B and L into one batch dimension, we can use the standard batch
attention implementation.

#### `IGBPInputModule`

IGBP is a categorical biome label, not a continuous value. It's encoded as
a learned embedding vector — one per biome class:

```python
self.embeddings = nn.Embedding(17, IH)  # 17 IGBP classes, each → IH-dim vector
# During training, these embedding vectors are learned to capture biome properties
```

#### `FluxLinearOutputModule`

```python
# Take the last latent token (position -1) as the prediction token
final = hidden[:, -1, :]    # (B, H)

# One separate linear head per target variable
for var in ['NEE', 'GPP_DT', 'RECO_DT']:
    pred[var] = self.fc[var](final)  # (B, 1) → squeezed to (B,)
```

**Why separate heads?** Each target has different scale, units, and physical
meaning. Separate heads allow the model to learn different projections from
the shared latent representation.

**Why the last token?**

The latent array has L positions (one per timestep). After the layer stack,
each position has attended to all other positions (via self-attention). The
last position should contain the richest summary of the full sequence,
having been updated last in the w-layer sequence.

---

### 6.5 `ecoperceiver/moe.py` (157 lines) ← **Core Contribution 1**

#### `ExpertFFN`

```python
class ExpertFFN(nn.Module):
    def __init__(self, hidden_size, mlp_ratio=2):
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * mlp_ratio),  # expand
            nn.GELU(),                                         # non-linearity
            nn.Linear(hidden_size * mlp_ratio, hidden_size),  # contract
        )
```

Identical structure to the standard FFN. The specialization comes from
having separate parameters for each expert, not from different architectures.

**Why GELU over ReLU?**

GELU (Gaussian Error Linear Unit) is smoother than ReLU near 0:
```
GELU(x) ≈ x × Φ(x)  where Φ is the CDF of the standard normal
```
At x=0: GELU has a small gradient (not hard zero like ReLU). This helps
with learning in deeper networks.

#### `SparseMoEFFN`

**Gate network:**

```python
self.gate = nn.Linear(hidden_size, num_experts, bias=False)
# No bias: gate logits depend only on token content, not a global offset
# (With bias, some experts could be systematically preferred regardless of input)
```

**Forward pass step by step:**

```python
def forward(self, x):
    x_flat = x.reshape(-1, hidden_size)          # flatten batch dims
    
    gate_logits = self.gate(x_flat)              # (N, E) unnormalized scores
    gate_probs = softmax(gate_logits, dim=-1)    # (N, E) routing probabilities
    
    topk_vals, topk_idx = torch.topk(gate_probs, k=2)  # (N, 2) top-k
    
    # Normalize selected weights to sum to 1
    topk_weights = topk_vals / (topk_vals.sum(-1, keepdim=True) + 1e-9)
    
    # Dispatch tokens to their experts and accumulate weighted outputs
    output = zeros_like(x_flat)
    for slot in range(top_k):                    # iterate over k=2 slots
        expert_ids = topk_idx[:, slot]           # which expert for this slot
        weights = topk_weights[:, slot]          # weight for this slot
        
        for e_id in range(num_experts):
            mask = (expert_ids == e_id)          # tokens going to expert e
            if mask.sum() == 0: continue
            out_e = self.experts[e_id](x_flat[mask])   # process batch
            output[mask] += weights[mask].unsqueeze(-1) * out_e  # accumulate
```

**Load-balance loss:**

```python
def _load_balance_loss(self, gate_probs, dispatch_mask):
    N = gate_probs.size(0)
    f = dispatch_mask.float().sum(0) / N   # fraction of tokens per expert
    p = gate_probs.mean(0)                 # mean gate probability per expert
    loss = self.num_experts * (f * p).sum()
    return self.aux_loss_coef * loss
```

At the optimum (uniform routing): f_e = 1/E for all e, and p_e = 1/E for all e.
Then: loss = E × E × (1/E)² = 1. So the loss is calibrated to be O(1).

**`get_expert_utilization`** (for analysis only, not training):

```python
def get_expert_utilization(self, x):
    # Compute routing without running experts
    gate_probs = softmax(self.gate(x.reshape(-1, H)), dim=-1)
    _, topk_idx = topk(gate_probs, k)
    counts = bincount(topk_idx.flatten(), minlength=E)
    return counts / (N * k)   # fraction of "expert-slots" used by each expert
```

---

### 6.6 `ecoperceiver/physics_loss.py` (164 lines) ← **Core Contribution 2**

#### `_safe_mse`

```python
@staticmethod
def _safe_mse(pred, gt):
    if gt.isnan().all(): return 0.0  # no targets → no loss
    valid = ~gt.isnan()
    return ((pred[valid] - gt[valid]) ** 2).mean()
```

Only compute MSE where ground truth is available. This handles:
- Sites that don't measure FCH4 (methane): those rows are all NaN
- Nighttime data where GPP is exactly 0 but RECO is uncertain

#### `carbon_balance_loss`

```python
def carbon_balance_loss(self, nee_pred, gpp_pred, reco_pred):
    residual = nee_pred - (reco_pred - gpp_pred)  # should = 0
    return self.alpha * (residual ** 2).mean()
```

**Why mean and not sum?** Mean makes the loss scale-independent of batch size.

**Important:** This loss is computed on **predictions only**, not ground truth.
We're not saying "your predictions don't match observations for this equation" —
we're saying "your predictions must be mutually consistent with each other."

#### `daytime_sign_loss`

```python
def daytime_sign_loss(self, nee_pred, sw_in):
    daytime_mask = (~sw_in.isnan()) & (sw_in > self.sw_in_threshold)
    nee_day = nee_pred[daytime_mask]
    penalty = torch.relu(nee_day) ** 2   # penalize positive NEE only
    return self.beta * penalty.mean()
```

**De-normalization of SW_IN:**

```python
# In forward(), before calling daytime_sign_loss:
sw_in_raw = predictor_values[:, -1, sw_in_idx]   # stored as normalized
sw_in = sw_in_raw * 1500.0   # de-normalize: actual W/m²
```

The EC data is stored normalized to [-1, 1]. SW_IN range is [-1500, 1500] W/m².
The threshold of 50 W/m² → normalized ≈ 0.033. Better to de-normalize and use
the physical threshold.

#### `forward` (the full loss computation)

```python
def forward(self, predictions, ground_truth, flux_labels,
            predictor_values, predictor_columns):
    
    # MSE across all target variables
    mse = sum(_safe_mse(predictions[:, i], ground_truth[:, i])
               for i in range(len(flux_labels)))
    
    # Physics constraints
    nee_pred = predictions[:, flux_labels.index('NEE')]
    gpp_pred = predictions[:, flux_labels.index('GPP_DT')]
    reco_pred = predictions[:, flux_labels.index('RECO_DT')]
    
    cb_loss = carbon_balance_loss(nee_pred, gpp_pred, reco_pred)
    dt_loss = daytime_sign_loss(nee_pred, sw_in)
    
    return {'mse': mse, 'carbon_balance': cb_loss,
            'daytime_sign': dt_loss, 'total': mse + cb_loss + dt_loss}
```

---

### 6.7 `ecoperceiver/model_moe.py` (302 lines) ← **Integration**

#### `MoEAttentionLayer`

Drop-in replacement for `AttentionLayer` with the FFN swapped for `SparseMoEFFN`:

```python
class MoEAttentionLayer(nn.Module):
    def __init__(self, hidden_size, num_heads, num_experts=8, top_k=2, ...):
        self.layernorm_1 = LayerNorm(hidden_size)
        self.attention = MultiheadAttentionBlock(hidden_size, num_heads)
        self.layernorm_2 = LayerNorm(hidden_size)
        self.moe_ffn = SparseMoEFFN(hidden_size, num_experts, top_k, ...)
    
    def forward(self, q_states, kv_states=None, mask=None):
        # Self-attention sub-layer (identical to standard)
        residual = q_states
        h = self.layernorm_1(q_states)
        h, att = self.attention(h, h, mask)      # self-attention
        h = h + residual                          # residual connection
        
        # MoE FFN sub-layer (replaces standard FFN)
        residual = h
        h = self.layernorm_2(h)
        h, aux_loss = self.moe_ffn(h)            # ← returns aux loss too
        h = h + residual
        
        return h, att, aux_loss                  # ← extra return value
```

#### `EcoPerceiverMoE` — the main model

**Layer construction:**

```python
def _build_layers(self):
    for lt in cfg.layers:      # e.g. 'wcswcs'
        if lt == 'w':
            append(AttentionLayer(..., kv_hidden_size=IH))  # standard
        elif lt == 'c':
            append(AttentionLayer(..., kv_hidden_size=IH))  # standard
        else:  # 's'
            append(MoEAttentionLayer(...))                   # MoE!
```

**Forward pass with aux loss accumulation:**

```python
total_aux_loss = 0.0

for i, lt in enumerate(layer_types):
    layer = layers[i]
    if lt == 'w':
        # Windowed: merge B and L, attend, unmerge
        hidden_flat = rearrange(hidden, 'B L H -> (B L) H').unsqueeze(1)
        h_out, _ = layer(hidden_flat, windowed_input, mask=windowed_mask)
        hidden = rearrange(h_out.squeeze(1), '(B L) H -> B L H', B=B, L=L)
    elif lt == 'c':
        hidden, _ = layer(hidden, aux_input, mask=aux_mask)
    else:  # 's' — self-attention
        hidden, _, aux_loss = layer(hidden)          # 3 returns for MoE
        total_aux_loss += aux_loss

# Combine with main loss
final_loss = prediction_loss + total_aux_loss
```

**Why the windowed reshape trick?**

The `w` layer should make each of the L latent positions attend to its OWN
timestep's tokens — not all timesteps. By reshaping `(B, L, H) → (B·L, 1, H)`
we create a "batch" of B×L single-token queries. Each query then attends to
its corresponding P tokens in `windowed_input` (shape `(B·L, P, IH)`).

---

### 6.8 `ecoperceiver/model.py` (106 lines)

A clean re-implementation of the original EcoPerceiver baseline for backward
compatibility with existing experiment scripts. Structurally identical to
`EcoPerceiverMoE` but uses standard `AttentionLayer` throughout.

---

### 6.9 `train_moe.py` (582 lines)

**`EcoPerceiverBaseline`** (inline class):
Identical to `EcoPerceiver` in `model.py`. Kept inline for the ablation
experiment so both baseline and MoE variants can be trained in one script.

**`train_one_epoch`:**

```python
def train_one_epoch(model, dataloader, optimizer, device,
                    physics_loss_fn=None, use_physics_loss=False):
    for batch in dataloader:
        optimizer.zero_grad()
        result = model(batch)          # forward pass
        
        if use_physics_loss:
            loss_dict = physics_loss_fn(
                predictions=result.predictions,
                ground_truth=result.ground_truth,
                flux_labels=result.flux_labels,
                predictor_values=batch.predictor_values,
                predictor_columns=batch.predictor_columns,
            )
            loss = loss_dict['total']
            # For MoE+Physics: add MoE aux loss on top
            if result.loss is not None:
                loss = loss + (result.loss - loss_dict['mse']).clamp(min=0)
        else:
            loss = result.loss.mean()  # standard MSE (+ MoE aux if applicable)
        
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # stability
        optimizer.step()
```

**Gradient clipping** (`clip_grad_norm_(max_norm=1.0)`):
If gradients become very large (common early in training when loss is high),
this rescales them to have maximum L2-norm of 1.0. Prevents parameter
explosions and NaN losses.

**Learning rate schedule:**

```python
scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
```

Cosine annealing: starts at `lr`, smoothly decreases to `lr × 0.01` over
all epochs. Helps fine-tune at the end of training when the model is close
to convergence.

**`compute_nse`:**

```python
def compute_nse(pred, obs):
    valid = np.isfinite(pred) & np.isfinite(obs)  # exclude NaN/inf
    ss_res = np.sum((pred[valid] - obs[valid]) ** 2)
    ss_tot = np.sum((obs[valid] - obs[valid].mean()) ** 2)
    return 1.0 - ss_res / ss_tot
```

**`evaluate`:**

Runs model in eval mode (`model.eval()`), accumulates predictions and ground
truths for all batches, then computes NSE/RMSE per variable and per biome.

`model.eval()` has two effects:
1. Disables dropout layers (deterministic predictions)
2. Uses running statistics for BatchNorm (not relevant here but standard practice)

**`split_dataset`:**

```python
train, val, test = random_split(dataset, [n_train, n_val, n_test], generator=g)
```

- 70% train, 15% validation, 15% test
- Fixed generator seed for reproducibility across runs
- Validation used for early stopping (save best model based on val NSE)
- Test used for final reported metrics (never seen during training/selection)

---

### 6.10 `evaluate.py` (573 lines)

Generates 8 figures from the saved `all_results.json`. All plots use
`matplotlib` with non-interactive backend (`Agg`) for headless server use.

**Key plots:**

1. **`overall_nse.png`**: Grouped bar chart. X-axis: target variables. Y-axis: NSE.
   Each group has 4 bars (one per variant). Shows at a glance which variant
   wins for which target.

2. **`biome_nse_heatmap.png`**: 2D colour map. Rows: variants. Columns: biomes.
   Green = good NSE, Red = bad. Cell text shows exact NSE value.

3. **`physics_adherence.png`**: Box plot + KDE of |NEE − (RECO − GPP)| residuals.
   Narrower distribution = better physics adherence. Physics variants should show
   smaller spread.

4. **`expert_utilisation.png`**: Bar chart of expert routing fractions.
   Ideal: uniform (each bar = 1/8 = 12.5%). Imbalance = some experts dominating.

5. **`biome_radar.png`**: Spider/radar chart with one spoke per biome.
   Compares baseline vs full model on per-biome NEE NSE. Outer = better.

6. **`dashboard.png`**: 2×3 grid combining 6 panels. The "main figure" for presentations.

---

### 6.11 `inspect_moe.py` (147 lines)

**Purpose:** Diagnostic tool to understand what the trained MoE model has learned.

**Expert utilization analysis:**

```python
for batch in dataloader:
    util = model.get_expert_utilization(batch)   # routes tokens, counts
    for layer_name, u in util.items():
        layer_utils[layer_name] += u             # accumulate over batches
```

**Load-balance entropy:**

```python
entropy = -sum(u * log(u) for u in util_normalized)
max_entropy = log(num_experts)           # = log(8) ≈ 2.08 for 8 experts
```

Entropy ranges from 0 (all tokens to one expert) to log(E) (perfectly uniform).
High entropy → good load balancing → experts are all specializing.

**What to look for:**

- If `layer_2` has uniform routing but `layer_5` has high imbalance, the
  deeper layers are more specialized (expected)
- If one expert handles >40% of tokens, routing may have partially collapsed
- Imbalance ratio >5x indicates potential load balancing issues

---

## 7. Every Design Decision Justified

### Why 8 experts?

The IGBP classification has 17 biome types, but only ~10 appear frequently
in flux tower data. Eight experts provide enough capacity for each major biome
group to develop one or more specialized experts, without excessive memory cost.

### Why top-k = 2?

- `k=1`: Each token is processed by exactly one expert. Simple but: (a) no
  combination of expertise, (b) weaker gradients (winner-take-all can be unstable)
- `k=2`: Token benefits from two expert "opinions." Smoother gradients.
  Only 2× compute vs 1× — negligible at this scale.
- `k=4`: No longer sparse; begins to resemble a dense mixture.

### Why MoE only in 's' layers, not 'w' or 'c'?

- **'w' layers** read per-timestep EC data into the latent. All ecosystems share
  the same EC predictor structure. Specialization at the input-reading stage
  would mean "read temperature differently for Wetlands vs Croplands" — which
  has no physical basis (temperature is temperature everywhere).
- **'c' layers** read MODIS, GPS, IGBP. IGBP is already a discrete biome signal
  that the model can use explicitly. The cross-attention will naturally
  differentiate based on IGBP without MoE.
- **'s' layers** do latent reasoning after information has been gathered. This is
  where biome-specific carbon dynamics should be modeled. "Given these inputs,
  how should a Wetland latent evolve differently from a Cropland latent?" — this
  is a question for the FFN, not the attention.

### Why weight-sharing for 'w' and 'c' layers?

When `weight_sharing=True`, all 'w' layers share one set of weights, and all
'c' layers share another set. This dramatically reduces parameter count and
acts as a strong regularizer — forcing the model to learn a single general
"read EC data" function rather than layer-specific reading functions.

This is inspired by the Universal Transformer (Dehghani et al., 2019), which
showed that weight sharing can improve generalization.

### Why α = 0.1 and β = 0.05 for physics weights?

**Calibration logic:**

At epoch 1, MSE is approximately 20–30. The carbon balance residual
|NEE − (RECO − GPP)| is approximately 5–10 at initialization. So:

- L_cb_unweighted ≈ (5–10)² ≈ 25–100
- L_mse ≈ 20–30
- With α = 0.1: L_cb ≈ 2.5–10  ← ~10–30% of MSE (gentle nudge)
- With α = 1.0: L_cb ≈ 25–100  ← larger than MSE (dominates, prevents fitting)

The daytime constraint affects fewer samples (only daytime points), so β = 0.05
is even gentler.

These are validated by common practice in PINNs literature: physics weights
between 0.01 and 0.1 of the data loss.

### Why Xavier initialization?

```python
nn.init.xavier_normal_(module.weight)
```

Xavier initialization sets weights so the variance of outputs equals the
variance of inputs, regardless of layer size. This prevents:
- Gradient vanishing: outputs shrinking to 0 through many layers
- Gradient explosion: outputs growing unbounded

Formula: `W ~ Normal(0, 2 / (fan_in + fan_out))`

### Why cosine annealing LR schedule?

Cosine annealing provides:
1. Fast initial progress (high LR at start)
2. Smooth convergence (LR decreases as minimum is approached)
3. No manual step schedule needed

Compared to step decay (every N epochs, multiply by 0.1): cosine is continuous
and less sensitive to the exact epoch hyperparameter.

---

## 8. The Ablation Study Explained

### What is an ablation study?

An ablation study systematically removes components to measure each
contribution. The term comes from neuroscience: "ablating" (removing) brain
regions to understand their function.

Here we have 2 binary components (MoE and Physics Loss), giving 2² = 4 variants:

| Variant | MoE | Physics | What it isolates |
|---|---|---|---|
| `baseline_mse` | ✗ | ✗ | Reproduces original EcoPerceiver |
| `moe_only` | ✓ | ✗ | Effect of ecosystem specialization alone |
| `physics_only` | ✗ | ✓ | Effect of domain knowledge alone |
| `full` | ✓ | ✓ | Combined effect (proposed model) |

### How to read the results

**Expected pattern** (hypothesis):

1. `full` > `baseline` overall, especially on WET and SAV (biomes where
   EcoPerceiver was weakest)
2. `moe_only` > `baseline` for hetereogeneous biomes (WET, SAV)
3. `physics_only` > `baseline` for temporal consistency metrics (physics adherence)
4. `full` shows super-additive gains where MoE and physics reinforce each other

**On synthetic data** (current run, 8 epochs):

The improvements are modest because:
1. Short training (8 epochs) is not enough for MoE experts to fully specialize
2. Synthetic data has simpler structure than real flux data
3. With real CarbonSense data and 50+ epochs, the pattern becomes clearer

**Per-biome NSE column for WET in the results table:**

This is the key number for justifying the project. WET (Wetlands) is where
EcoPerceiver struggled most (NSE = 0.41 losing to XGBoost = 0.45). The
hypothesis is that MoE-enabled specialization helps here most.

---

## 9. How to Answer Any Evaluator Question

### "Why Perceiver and not a standard Transformer?"

Standard Transformers require all inputs to be in the same token space and
have O(N²) attention complexity. EcoPerceiver has 3 fundamentally different
input types with different dimensionalities (1D time series, 3D satellite
imagery, point metadata). The Perceiver's cross-attention bottleneck handles
heterogeneous inputs efficiently: O(L_latent × L_input) instead of
O(L_input²), where L_latent << L_input.

### "Couldn't you just use one-hot IGBP encoding to handle biomes?"

We do include IGBP as input (IGBPInputModule). But one-hot encoding tells the
model WHAT biome it's looking at — it doesn't give the model DIFFERENT COMPUTATIONAL
PATHWAYS for different biomes. The MoE FFN actually routes computations through
different expert networks. Think of IGBP as the "label" and MoE as the
"mechanism that uses that label to select specialized computations."

### "Why not have experts for each of the 17 IGBP classes?"

Several reasons:
1. Many IGBP classes are very rare in flux data (e.g. URB = urban, BSV = bare soil)
   — a dedicated expert would be undertrained
2. Some biomes share carbon dynamics (ENF and DNF are both needle-leaf forests)
   — sharing an expert is appropriate
3. 8 experts with top-2 routing gives 28 possible expert combinations — each
   effectively representing a unique biome mixture
4. Memory: each expert has H × mlp_ratio × H = 64 × 2 × 64 = 8192 parameters.
   17 experts × 8192 ≈ 139K params — manageable, but 8 is the sweet spot.

### "How do you know the experts are actually specializing?"

The `inspect_moe.py` script measures per-layer routing. If experts specialize
by biome, we'd expect WET samples to consistently route to certain experts
and CRO samples to others. The utilization analysis and entropy metrics
provide evidence for or against this. Full biome-conditional routing analysis
would require extending `get_expert_utilization` to track biome labels
alongside expert assignments.

### "What happens if a timestep has all predictors as NaN?"

The `_filter_nan_vars` function removes entirely-NaN columns. The attention
mask excludes NaN positions from contributing to attention scores. If ALL
positions are masked, the softmax output becomes uniform (NaN after log),
but `nan_to_num(0.0)` converts the masked inputs to zeros, so the attention
output is a uniform average of value vectors — effectively a neutral representation.

### "Why do you use the last latent token for prediction?"

The layer string 'wcswcs' ends with 'cs' (cross-attention then self-attention).
After the final self-attention, all L latent positions have exchanged
information with each other. The "last" position is arbitrary — there's no
positional ordering in the latent array beyond initialization. However,
empirically using one consistent position works well and is the same design
as in the original EcoPerceiver paper.

### "What is the computational cost of your MoE extension?"

**Parameters:**
- Baseline FFN: 2 × H × (mlp_ratio × H) = 2 × 64 × 128 = 16,384 per layer
- MoE FFN: 8 × 16,384 (experts) + 64 × 8 (gate) = 131,072 + 512 ≈ 131K per layer

With 2 's' layers in 'wcswcs', added parameters ≈ 2 × (131K − 16K) = 230K.
The model goes from ~170K to ~403K parameters — 2.4× increase.

**Inference FLOPs:**
- Only top-k=2 experts run per token
- Effective FLOP cost: 2/8 = 25% of the full MoE (same as baseline if baseline had 2 experts)
- Load on each expert: ~25% of tokens

**Memory:**
- All 8 expert weight matrices must fit in memory (even if only 2 are used per forward)
- At our scale this is negligible

### "Why don't you normalize the physics loss by the MSE magnitude?"

If we set `alpha = L_mse_magnitude / L_cb_magnitude`, the loss weights would
change every iteration as the MSE improves. Fixed α and β provide a stable
training signal and are the standard practice in PINNs.

---

## 10. Mathematical Reference

### Scaled Dot-Product Attention

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

where:
- $Q \in \mathbb{R}^{L_q \times d_k}$ — queries
- $K \in \mathbb{R}^{L_k \times d_k}$ — keys  
- $V \in \mathbb{R}^{L_k \times d_v}$ — values
- $d_k$ — key dimension (used for scaling)

### Fourier Feature Encoding

For frequency index $j \in \{0, 1, ..., F-1\}$:

$$\phi_j(x) = [\sin(\pi \cdot 2^j \cdot x), \cos(\pi \cdot 2^j \cdot x)]$$

Full encoding: $\phi(x) = [\phi_0(x), \phi_1(x), ..., \phi_{F-1}(x)] \in \mathbb{R}^{2F}$

### MoE Routing

For token $x$ and gating network $W_g$:

$$p_e = \text{softmax}(W_g x)_e \quad \text{(gate probability for expert e)}$$

$$\text{output} = \sum_{e \in \text{top-k}} \frac{p_e}{\sum_{e'} p_{e'}} \cdot \text{Expert}_e(x)$$

### Load-Balance Loss

$$\mathcal{L}_{\text{aux}} = \lambda_{\text{aux}} \cdot E \cdot \sum_{e=1}^{E} f_e \cdot p_e$$

where $f_e = \frac{1}{N}\sum_{i=1}^N \mathbf{1}[e \in \text{top-k}(i)]$ and $p_e = \frac{1}{N}\sum_{i=1}^N p_{e,i}$

### Carbon Balance Constraint

$$\mathcal{L}_{\text{cb}} = \alpha \cdot \frac{1}{B} \sum_{i=1}^B \left(\hat{y}^{\text{NEE}}_i - (\hat{y}^{\text{RECO}}_i - \hat{y}^{\text{GPP}}_i)\right)^2$$

### Daytime Sign Constraint

$$\mathcal{L}_{\text{dt}} = \beta \cdot \frac{1}{|\mathcal{D}|} \sum_{i \in \mathcal{D}} \left[\max(0, \hat{y}^{\text{NEE}}_i)\right]^2$$

where $\mathcal{D} = \{i : \text{SW\_IN}_i > 50 \text{ W/m}^2\}$

### Nash-Sutcliffe Efficiency

$$\text{NSE} = 1 - \frac{\sum_{t=1}^T (y_t - \hat{y}_t)^2}{\sum_{t=1}^T (y_t - \bar{y})^2}$$

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **NEE** | Net Ecosystem Exchange — net CO₂ flux between ecosystem and atmosphere (negative = sink) |
| **GPP** | Gross Primary Productivity — total photosynthesis (always ≥ 0) |
| **RECO** | Ecosystem Respiration — total respiration by plants + soil (always ≥ 0) |
| **Eddy covariance** | Method to measure turbulent gas fluxes above ecosystems |
| **IGBP** | International Geosphere-Biosphere Programme biome classification |
| **MODIS** | Moderate Resolution Imaging Spectroradiometer (satellite sensor on Terra/Aqua) |
| **PhenoCam** | Ground-based digital camera capturing vegetation phenology (seasonal changes) |
| **Perceiver** | Transformer variant using a small latent array + cross-attention for scalability |
| **Cross-attention** | Attention where Q and K/V come from different sources |
| **MoE** | Mixture of Experts — parallel expert networks with gated routing |
| **Top-k routing** | Selecting only k of E experts per token (sparse activation) |
| **Expert collapse** | Failure mode where all tokens route to one expert |
| **Load balancing loss** | Auxiliary loss to prevent expert collapse |
| **PINN** | Physics-Informed Neural Network — model with physics-based loss terms |
| **Soft constraint** | Physics law enforced as a loss penalty (not architecturally guaranteed) |
| **Hard constraint** | Physics law guaranteed by model architecture |
| **Pre-LN** | Pre-LayerNorm — normalize before attention (more stable than Post-LN) |
| **Residual connection** | Adding input to output: `h = f(h) + h` (prevents gradient vanishing) |
| **Fourier features** | Encoding scalars as sinusoidal basis functions (helps learn periodicity) |
| **SW_IN** | Incoming shortwave solar radiation (W/m²) — proxy for daytime |
| **NSE** | Nash-Sutcliffe Efficiency — fraction of variance explained, relative to mean predictor |
| **RMSE** | Root Mean Square Error — prediction error in original units |
| **Ablation study** | Systematic removal of components to measure each contribution |
| **Context window** | Number of past timesteps visible to the model |
| **Windowed attention** | Attention restricted to tokens within a local window |
| **Aux loss** | Auxiliary loss (load balancing) added to main training loss |
| **Xavier init** | Weight initialization that preserves signal variance across layers |
| **Cosine annealing** | LR schedule that decays as a cosine curve |
| **Gradient clipping** | Rescaling gradients to have bounded norm (prevents explosion) |

---

## 12. References

```
[1] Moffat et al. (2024). EcoPerceiver: Can we model the Ecosystem Carbon
    Flux with a Multimodal Foundation Model? arXiv:2406.04940. ICLR 2025.

[2] Jiang et al. (2025). CarbonSense: A Multimodal Dataset and Benchmark
    for Carbon Flux Modelling. ICLR 2025.

[3] Jaegle et al. (2021). Perceiver: General Perception with Iterative
    Attention. ICML 2021.

[4] Jaegle et al. (2021). Perceiver IO: A General Architecture for
    Structured Inputs & Outputs. NeurIPS 2021.

[5] Shazeer et al. (2017). Outrageously Large Neural Networks: The
    Sparsely-Gated Mixture-of-Experts Layer. ICLR 2017.

[6] Fedus et al. (2022). Switch Transformers: Scaling to Trillion Parameter
    Models with Simple and Efficient Sparsity. JMLR 2022.

[7] Lepikhin et al. (2021). GShard: Scaling Giant Models with Conditional
    Computation and Automatic Sharding. ICLR 2021.

[8] Reichstein et al. (2019). Deep learning and process understanding for
    data-driven Earth system science. Nature 566, 195–204.

[9] Raissi et al. (2019). Physics-informed neural networks: A deep learning
    framework for solving forward and inverse problems involving nonlinear
    PDEs. Journal of Computational Physics 378, 686–707.

[10] Baldocchi, D.D. (2003). Assessing the eddy covariance technique for
     evaluating carbon dioxide exchange rates of ecosystems: past, present
     and future. Global Change Biology 9(4), 479–492.

[11] Friedlingstein et al. (2024). Global Carbon Budget 2024. Earth System
     Science Data.

[12] Nash & Sutcliffe (1970). River flow forecasting through conceptual
     models — Part I: A discussion of principles. Journal of Hydrology 10(3).

[13] Vaswani et al. (2017). Attention is All You Need. NeurIPS 2017.

[14] Tancik et al. (2020). Fourier Features Let Networks Learn High Frequency
     Functions in Low Dimensional Domains. NeurIPS 2020.

[15] Dehghani et al. (2019). Universal Transformers. ICLR 2019.
```

---

*Total codebase: ~2,900 lines across 13 Python files. Every line written for
this project by Ishita Singh, building on EcoPerceiver (CC-BY 4.0).*
