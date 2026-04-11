"""
train_moe.py — Training + evaluation script for EcoPerceiverMoE ablations.

Four ablation variants:
  baseline_mse  : original EcoPerceiver-style model, MSE loss only
  moe_only      : MoE FFN, MSE loss
  physics_only  : standard FFN, physics-informed loss
  full          : MoE FFN + physics-informed loss  (proposed)

Usage (no GPU required, uses synthetic data by default):
    python train_moe.py --run_all_ablations --epochs 5 --batch_size 16
    python train_moe.py --experiment full --epochs 10 --batch_size 32
    python train_moe.py --data_dir data/ --experiment full --epochs 20
"""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from ecoperceiver.components import EcoPerceiverConfig, AttentionLayer, FluxLinearOutputModule, \
    ECInputModule, GeoInputModule, IGBPInputModule, ModisLinearInputModule, PhenocamRGBInputModule
from ecoperceiver.dataset import EcoPerceiverLoaderConfig
from ecoperceiver.moe import SparseMoEFFN
from ecoperceiver.model_moe import EcoPerceiverMoE, MoEConfig
from ecoperceiver.physics_loss import PhysicsInformedLoss
from ecoperceiver.synthetic_dataset import SyntheticCarbonDataset


# ---------------------------------------------------------------------------
# Baseline model (no MoE — uses standard AttentionLayer throughout)
# ---------------------------------------------------------------------------

from ecoperceiver.components import EcoPerceiverOutput
from einops import rearrange


class EcoPerceiverBaseline(nn.Module):
    """Standard EcoPerceiver with no MoE, used as the baseline."""

    def __init__(self, config: EcoPerceiverConfig):
        super().__init__()
        self.config = config
        self.windowed_modules = nn.ModuleList([ECInputModule(config)])
        self.auxiliary_modules = nn.ModuleList([
            ModisLinearInputModule(config),
            GeoInputModule(config),
            IGBPInputModule(config),
            PhenocamRGBInputModule(config),
        ])
        self.modality_dropout = nn.Dropout(p=config.obs_dropout)
        IH = 2 * config.num_frequencies + config.input_embedding_dim
        self.input_hidden_dim = IH
        self.latent_embeddings = nn.Embedding(config.context_length, config.latent_space_dim)

        if config.weight_sharing:
            w = AttentionLayer(config.latent_space_dim, config.num_heads, config.mlp_ratio, kv_hidden_size=IH)
            c = AttentionLayer(config.latent_space_dim, config.num_heads, config.mlp_ratio, kv_hidden_size=IH)
            self.layers = nn.ModuleList([
                w if lt == 'w' else c if lt == 'c' else
                AttentionLayer(config.latent_space_dim, config.num_heads, config.mlp_ratio)
                for lt in config.layers
            ])
        else:
            self.layers = nn.ModuleList([
                AttentionLayer(config.latent_space_dim, config.num_heads, config.mlp_ratio,
                               kv_hidden_size=IH if lt in ('w', 'c') else None)
                for lt in config.layers
            ])
        self.layer_types = list(config.layers)
        self.output_module = FluxLinearOutputModule(config)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if hasattr(m, '_skip_init') and m._skip_init:
            return
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _collect_inputs(self, batch, modules):
        inputs, masks = [], []
        for m in modules:
            ip, mask = m(batch)
            if ip is None or mask is None:
                continue
            inputs.append(ip)
            masks.append(mask)
        if not inputs:
            return None, None
        return torch.cat(inputs, dim=-2), torch.cat(masks, dim=-1)

    def forward(self, batch):
        device = self.latent_embeddings.weight.device
        windowed_input, windowed_mask = self._collect_inputs(batch, self.windowed_modules)
        aux_input, aux_mask = self._collect_inputs(batch, self.auxiliary_modules)
        B, L, _ = batch.predictor_values.shape
        hidden = self.latent_embeddings.weight.unsqueeze(0).expand(B, -1, -1).clone()

        for i, lt in enumerate(self.layer_types):
            layer = self.layers[i]
            if lt == 'w' and windowed_input is not None:
                hidden_flat = rearrange(hidden, 'B L H -> (B L) H').unsqueeze(1)
                h_out, _ = layer(hidden_flat, windowed_input, mask=windowed_mask)
                hidden = rearrange(h_out.squeeze(1), '(B L) H -> B L H', B=B, L=L)
            elif lt == 'c' and aux_input is not None:
                hidden, _ = layer(hidden, aux_input, mask=aux_mask)
            else:
                hidden, _ = layer(hidden)

        return self.output_module(hidden, batch)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_nse(pred: np.ndarray, obs: np.ndarray) -> float:
    """Nash-Sutcliffe Efficiency (1 = perfect, 0 = mean predictor, <0 = worse)."""
    valid = np.isfinite(pred) & np.isfinite(obs)
    if valid.sum() < 2:
        return float('nan')
    p, o = pred[valid], obs[valid]
    ss_res = np.sum((p - o) ** 2)
    ss_tot = np.sum((o - o.mean()) ** 2)
    if ss_tot < 1e-10:
        return float('nan')
    return float(1.0 - ss_res / ss_tot)


def compute_rmse(pred: np.ndarray, obs: np.ndarray) -> float:
    valid = np.isfinite(pred) & np.isfinite(obs)
    if valid.sum() == 0:
        return float('nan')
    return float(np.sqrt(np.mean((pred[valid] - obs[valid]) ** 2)))


def evaluate(model, dataloader, device, physics_loss_fn=None) -> dict:
    """Run model on dataloader and return metric dict."""
    model.eval()
    all_preds: Dict[str, List] = {}
    all_gt: Dict[str, List] = {}
    biome_preds: Dict[str, Dict[str, List]] = {}

    with torch.no_grad():
        for batch in dataloader:
            batch.predictor_values = batch.predictor_values.to(device)
            batch.aux_values = batch.aux_values.to(device)
            if batch.target_values is not None:
                batch.target_values = batch.target_values.to(device)

            result = model(batch)
            preds = result.predictions.cpu().numpy()   # (B, num_targets)
            gt = result.ground_truth
            if gt is None:
                continue
            gt = gt.cpu().numpy()

            for j, name in enumerate(result.flux_labels):
                if name not in all_preds:
                    all_preds[name] = []
                    all_gt[name] = []
                all_preds[name].append(preds[:, j])
                all_gt[name].append(gt[:, j])

            # Per-biome accumulation
            for bi, biome in enumerate(batch.igbp):
                if biome not in biome_preds:
                    biome_preds[biome] = {n: ([], []) for n in result.flux_labels}
                for j, name in enumerate(result.flux_labels):
                    biome_preds[biome][name][0].append(preds[bi:bi+1, j])
                    biome_preds[biome][name][1].append(gt[bi:bi+1, j])

    metrics = {}
    for name in all_preds:
        p = np.concatenate(all_preds[name])
        g = np.concatenate(all_gt[name])
        metrics[f'nse_{name}'] = compute_nse(p, g)
        metrics[f'rmse_{name}'] = compute_rmse(p, g)

    # Per-biome NSE for NEE
    biome_nse = {}
    for biome, tgt_dict in biome_preds.items():
        if 'NEE' in tgt_dict:
            p = np.concatenate(tgt_dict['NEE'][0])
            g = np.concatenate(tgt_dict['NEE'][1])
            biome_nse[biome] = compute_nse(p, g)
    metrics['biome_nse'] = biome_nse

    return metrics


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, dataloader, optimizer, device,
                    physics_loss_fn=None, use_physics_loss=False,
                    grad_clip=1.0) -> dict:
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_cb = 0.0
    total_dt = 0.0
    total_aux = 0.0
    num_batches = 0

    for batch in dataloader:
        # Move tensors to device
        batch.predictor_values = batch.predictor_values.to(device)
        batch.aux_values = batch.aux_values.to(device)
        if batch.target_values is not None:
            batch.target_values = batch.target_values.to(device)

        optimizer.zero_grad()
        result = model(batch)

        if use_physics_loss and physics_loss_fn is not None and result.predictions is not None:
            gt = result.ground_truth
            loss_dict = physics_loss_fn(
                predictions=result.predictions,
                ground_truth=gt,
                flux_labels=result.flux_labels,
                predictor_values=batch.predictor_values,
                predictor_columns=batch.predictor_columns,
            )
            loss = loss_dict['total']
            # Add MoE aux loss if present
            if result.loss is not None:
                # result.loss already includes MoE aux in EcoPerceiverMoE
                # For physics variants: subtract standard MSE from model loss, add physics total
                loss = loss_dict['total'] + (result.loss - loss_dict['mse']).clamp(min=0)
            total_cb += loss_dict['carbon_balance'].item()
            total_dt += loss_dict['daytime_sign'].item()
            total_mse += loss_dict['mse'].item()
        else:
            if result.loss is None:
                continue
            loss = result.loss
            if loss.dim() > 0:
                loss = loss.mean()
            total_mse += loss.item()

        if not torch.isfinite(loss):
            print(f"  Warning: non-finite loss {loss.item()}, skipping batch")
            continue

        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    if num_batches == 0:
        return {'loss': float('nan')}

    return {
        'loss': total_loss / num_batches,
        'mse': total_mse / num_batches,
        'carbon_balance': total_cb / num_batches,
        'daytime_sign': total_dt / num_batches,
    }


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def build_dataset(args, config: EcoPerceiverLoaderConfig):
    """Try real database first; fall back to synthetic data."""
    if args.data_dir:
        sql_file = Path(args.data_dir) / 'carbonsense_v2.sql'
        if sql_file.exists():
            from ecoperceiver.dataset import EcoPerceiverDataset
            print(f"Using real CarbonSense data from {sql_file}")
            dataset = EcoPerceiverDataset(args.data_dir, config)
            return dataset

    print("No real database found — using synthetic carbon flux data.")
    print(f"  Generating {args.num_synthetic} synthetic samples...")
    dataset = SyntheticCarbonDataset(
        num_samples=args.num_synthetic,
        config=config,
        seed=42,
    )
    return dataset


def split_dataset(dataset, val_frac=0.15, test_frac=0.15, seed=42):
    n = len(dataset)
    n_test = max(1, int(n * test_frac))
    n_val = max(1, int(n * val_frac))
    n_train = n - n_val - n_test
    g = torch.Generator().manual_seed(seed)
    return random_split(dataset, [n_train, n_val, n_test], generator=g)


# ---------------------------------------------------------------------------
# Build model
# ---------------------------------------------------------------------------

def build_model(variant: str, config: EcoPerceiverConfig, moe_config: MoEConfig) -> nn.Module:
    if variant in ('baseline_mse', 'physics_only'):
        return EcoPerceiverBaseline(config)
    else:  # 'moe_only', 'full'
        return EcoPerceiverMoE(config, moe_config)


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '  nan  '
    return f'{v:+.4f}'


def print_epoch(epoch, train_stats, val_metrics, flux_labels):
    nse_str = '  '.join(f'NSE_{n}={fmt(val_metrics.get(f"nse_{n}"))}' for n in flux_labels)
    print(f"  Epoch {epoch:3d} | loss={train_stats['loss']:.4f} | {nse_str}")


def print_ablation_table(all_results: dict, flux_labels: tuple):
    """Print a compact summary table of all ablation results."""
    VARIANTS = ['baseline_mse', 'moe_only', 'physics_only', 'full']
    KEY_BIOMES = ['WET', 'SAV', 'ENF', 'CRO', 'GRA', 'DBF']

    print('\n' + '=' * 78)
    print('ABLATION RESULTS — Overall NSE')
    print('=' * 78)
    header = f"{'Variant':<18}" + ''.join(f'  NSE_{n:<10}' for n in flux_labels)
    print(header)
    print('-' * 78)
    for v in VARIANTS:
        if v not in all_results:
            continue
        r = all_results[v]['test_metrics']
        row = f"{v:<18}" + ''.join(f"  {fmt(r.get(f'nse_{n}')):<12}" for n in flux_labels)
        print(row)

    print('\n' + '=' * 78)
    print('Per-Biome NEE NSE (test set)')
    print('=' * 78)
    bheader = f"{'Variant':<18}" + ''.join(f'  {b:<8}' for b in KEY_BIOMES)
    print(bheader)
    print('-' * 78)
    for v in VARIANTS:
        if v not in all_results:
            continue
        biome_nse = all_results[v]['test_metrics'].get('biome_nse', {})
        row = f"{v:<18}" + ''.join(f"  {fmt(biome_nse.get(b)):<10}" for b in KEY_BIOMES)
        print(row)
    print('=' * 78 + '\n')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_experiment(variant: str, args, dataset, model_config, moe_config,
                   physics_loss_fn, device):
    """Train and evaluate one ablation variant. Returns metrics dict."""

    use_moe = variant in ('moe_only', 'full')
    use_physics = variant in ('physics_only', 'full')

    print(f'\n{"=" * 60}')
    print(f'  Variant: {variant}  |  MoE={use_moe}  |  Physics loss={use_physics}')
    print(f'{"=" * 60}')

    # Data splits
    train_ds, val_ds, test_ds = split_dataset(dataset, seed=args.seed)
    print(f"  Train={len(train_ds)}  Val={len(val_ds)}  Test={len(test_ds)}")

    col_fn = dataset.dataset.collate_fn if hasattr(dataset, 'dataset') else dataset.collate_fn
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=0, collate_fn=col_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=0, collate_fn=col_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=0, collate_fn=col_fn)

    model = build_model(variant, model_config, moe_config).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {num_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)

    # Cosine LR schedule
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    best_val_nse = -float('inf')
    best_state = None
    history = []

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(
            model, train_loader, optimizer, device,
            physics_loss_fn=physics_loss_fn,
            use_physics_loss=use_physics,
        )
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step()

        # Track best by overall NEE NSE on val set
        val_nse = val_metrics.get('nse_NEE', float('-inf'))
        if isinstance(val_nse, float) and not math.isnan(val_nse) and val_nse > best_val_nse:
            best_val_nse = val_nse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        history.append({'epoch': epoch, **train_stats,
                        'val_nse_NEE': val_metrics.get('nse_NEE')})

        if epoch % max(1, args.epochs // 5) == 0 or epoch == 1:
            flux_labels = list(model_config.targets)
            print_epoch(epoch, train_stats, val_metrics, flux_labels)

    elapsed = time.time() - t0
    print(f"  Training complete in {elapsed:.1f}s")

    # Load best model and evaluate on test set
    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device)

    # Save checkpoint
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        ckpt_path = out / f'{variant}_best.pt'
        torch.save({'model_state': best_state or model.state_dict(),
                    'config': model_config, 'moe_config': moe_config,
                    'variant': variant}, ckpt_path)
        print(f"  Saved checkpoint: {ckpt_path}")

    return {'test_metrics': test_metrics, 'history': history, 'elapsed_s': elapsed}


def main():
    parser = argparse.ArgumentParser(description='Train EcoPerceiverMoE ablations')
    parser.add_argument('--data_dir', default=None,
                        help='Path to directory containing carbonsense_v2.sql (optional)')
    parser.add_argument('--experiment', default='full',
                        choices=['baseline_mse', 'moe_only', 'physics_only', 'full'],
                        help='Which ablation variant to run (ignored if --run_all_ablations)')
    parser.add_argument('--run_all_ablations', action='store_true',
                        help='Run all 4 variants and print comparison table')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--num_synthetic', type=int, default=2000,
                        help='Number of synthetic samples when no real data available')
    parser.add_argument('--context_length', type=int, default=16)
    parser.add_argument('--latent_dim', type=int, default=64)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_experts', type=int, default=8)
    parser.add_argument('--top_k', type=int, default=2)
    parser.add_argument('--layers', default='wcswcs')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'auto'])
    parser.add_argument('--output_dir', default='outputs/')
    args = parser.parse_args()

    # Device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Configs
    targets = ('NEE', 'GPP_DT', 'RECO_DT')
    loader_config = EcoPerceiverLoaderConfig(
        targets=targets,
        context_length=args.context_length,
        use_modis=False,
        use_phenocam=False,
    )
    model_config = EcoPerceiverConfig(
        latent_space_dim=args.latent_dim,
        num_frequencies=8,
        input_embedding_dim=16,
        context_length=args.context_length,
        num_heads=args.num_heads,
        mlp_ratio=2,
        obs_dropout=0.1,
        weight_sharing=True,
        layers=args.layers,
        targets=targets,
    )
    moe_config = MoEConfig(
        num_experts=args.num_experts,
        top_k=args.top_k,
        aux_loss_coef=0.01,
    )
    physics_loss_fn = PhysicsInformedLoss(alpha=0.1, beta=0.05)

    # Dataset
    dataset = build_dataset(args, loader_config)
    print(f"Dataset size: {len(dataset)} samples")

    # Run experiments
    variants = (['baseline_mse', 'moe_only', 'physics_only', 'full']
                if args.run_all_ablations else [args.experiment])

    all_results = {}
    for variant in variants:
        result = run_experiment(
            variant, args, dataset, model_config, moe_config,
            physics_loss_fn, device
        )
        all_results[variant] = result

    # Print ablation table
    if args.run_all_ablations:
        print_ablation_table(all_results, targets)
    else:
        v = args.experiment
        tm = all_results[v]['test_metrics']
        print(f'\nTest metrics for [{v}]:')
        for k, val in tm.items():
            if k == 'biome_nse':
                print(f'  Per-biome NEE NSE:')
                for biome, nse in sorted(val.items()):
                    print(f'    {biome:<6}: {fmt(nse)}')
            else:
                print(f'  {k}: {fmt(val) if isinstance(val, float) else val}')

    # Save all results JSON
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)

        def _serialise(obj):
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            if isinstance(obj, dict):
                return {k: _serialise(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_serialise(v) for v in obj]
            return obj

        results_path = out / 'all_results.json'
        serialisable = {
            v: {
                'test_metrics': {
                    k: _serialise(val) for k, val in r['test_metrics'].items()
                    if k != 'biome_nse'
                },
                'biome_nse_NEE': _serialise(r['test_metrics'].get('biome_nse', {})),
                'elapsed_s': r['elapsed_s'],
            }
            for v, r in all_results.items()
        }
        # Also persist training history for loss-curve plotting
        for v, r in all_results.items():
            serialisable[v]['history'] = r.get('history', [])
        results_path.write_text(json.dumps(serialisable, indent=2))
        print(f"Results saved to {results_path}")


if __name__ == '__main__':
    main()
