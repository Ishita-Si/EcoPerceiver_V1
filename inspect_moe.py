"""
inspect_moe.py — Load a trained MoE checkpoint and print diagnostics.

Usage:
    python inspect_moe.py                         # auto-finds outputs/full_best.pt
    python inspect_moe.py --checkpoint outputs/full_best.pt
    python inspect_moe.py --checkpoint outputs/moe_only_best.pt --num_samples 200
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ecoperceiver.components import EcoPerceiverConfig
from ecoperceiver.dataset import EcoPerceiverLoaderConfig
from ecoperceiver.model_moe import EcoPerceiverMoE, MoEConfig
from ecoperceiver.synthetic_dataset import SyntheticCarbonDataset
from torch.utils.data import DataLoader


def fmt_pct(v):
    return f'{v * 100:.1f}%'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--num_samples', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--context_length', type=int, default=16)
    parser.add_argument('--latent_dim', type=int, default=64)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_experts', type=int, default=8)
    parser.add_argument('--top_k', type=int, default=2)
    parser.add_argument('--layers', default='wcswcs')
    args = parser.parse_args()

    # Resolve checkpoint
    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path('outputs/full_best.pt')
    if not ckpt_path.exists():
        # Try moe_only
        ckpt_path = Path('outputs/moe_only_best.pt')
    if not ckpt_path.exists():
        print("No MoE checkpoint found. Run train_moe.py first.")
        return

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    # Reconstruct config
    stored_config = ckpt.get('config')
    stored_moe = ckpt.get('moe_config')
    if stored_config is None:
        stored_config = EcoPerceiverConfig(
            latent_space_dim=args.latent_dim,
            num_frequencies=8,
            input_embedding_dim=16,
            context_length=args.context_length,
            num_heads=args.num_heads,
            mlp_ratio=2,
            obs_dropout=0.0,
            weight_sharing=True,
            layers=args.layers,
            targets=('NEE', 'GPP_DT', 'RECO_DT'),
        )
    if stored_moe is None:
        stored_moe = MoEConfig(num_experts=args.num_experts, top_k=args.top_k)

    model = EcoPerceiverMoE(stored_config, stored_moe)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    moe_params = sum(p.numel() for n, p in model.named_parameters() if 'moe_ffn' in n)
    gate_params = sum(p.numel() for n, p in model.named_parameters() if 'gate' in n)

    print(f"\n{'=' * 50}")
    print(f"  Model: {ckpt.get('variant', 'MoE variant')}")
    print(f"  Total parameters : {num_params:,}")
    print(f"  MoE FFN params   : {moe_params:,}  ({fmt_pct(moe_params / max(num_params, 1))})")
    print(f"  Gate params      : {gate_params:,}")
    print(f"{'=' * 50}\n")

    # Build synthetic dataset
    loader_config = EcoPerceiverLoaderConfig(
        targets=tuple(stored_config.targets),
        context_length=stored_config.context_length,
        use_modis=False,
        use_phenocam=False,
    )
    dataset = SyntheticCarbonDataset(args.num_samples, loader_config, seed=99)
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)

    # Accumulate expert utilisation per layer
    layer_utils = {}   # layer_name -> (num_experts,) running sum
    biome_expert_counts = {}  # biome -> layer -> (num_experts,) count

    with torch.no_grad():
        for batch in loader:
            util = model.get_expert_utilization(batch)
            for lname, u in util.items():
                if lname not in layer_utils:
                    layer_utils[lname] = np.zeros(len(u))
                layer_utils[lname] += u

            # Also forward for predictions
            result = model(batch)

    # Normalise utilisation
    n_batches = len(loader)
    for lname in layer_utils:
        layer_utils[lname] /= n_batches

    print("Expert utilisation per MoE layer (fraction of tokens routed to each expert):")
    print(f"  Uniform baseline: {fmt_pct(1 / stored_moe.num_experts)}")
    print()
    for lname, util in sorted(layer_utils.items()):
        util_str = '  '.join(fmt_pct(u) for u in util)
        max_e = np.argmax(util)
        min_e = np.argmin(util)
        imbalance = util.max() / (util.min() + 1e-9)
        print(f"  {lname}:")
        print(f"    [{util_str}]")
        print(f"    Most used: Expert {max_e} ({fmt_pct(util[max_e])}), "
              f"Least used: Expert {min_e} ({fmt_pct(util[min_e])}), "
              f"Imbalance ratio: {imbalance:.2f}x")
        print()

    # Entropy of utilisation (higher = more uniform = better load balancing)
    print("Load-balance entropy per layer (higher = more uniform routing):")
    for lname, util in sorted(layer_utils.items()):
        util_safe = util + 1e-12
        util_safe /= util_safe.sum()
        entropy = -np.sum(util_safe * np.log(util_safe))
        max_entropy = math.log(stored_moe.num_experts)
        print(f"  {lname}: H = {entropy:.3f} / {max_entropy:.3f} "
              f"({fmt_pct(entropy / max_entropy)} of max)")

    print(f"\nDone. Inspected {args.num_samples} synthetic samples.")


if __name__ == '__main__':
    main()
