"""
Sparse Mixture-of-Experts FFN layer.

Replaces the standard two-layer FFN inside self-attention blocks.
Each token is routed to the top-k of num_experts expert networks.
An auxiliary load-balancing loss (Switch Transformer style) is returned
alongside the output so it can be added to the main training loss.

References
----------
- Shazeer et al. (2017) "Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer"
- Fedus et al. (2022) "Switch Transformers"
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ExpertFFN(nn.Module):
    """A single expert: a two-layer MLP with GELU activation."""

    def __init__(self, hidden_size: int, mlp_ratio: int = 2):
        super().__init__()
        inner = hidden_size * mlp_ratio
        self.net = nn.Sequential(
            nn.Linear(hidden_size, inner),
            nn.GELU(),
            nn.Linear(inner, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SparseMoEFFN(nn.Module):
    """
    Sparse Mixture-of-Experts feed-forward network.

    Parameters
    ----------
    hidden_size   : transformer hidden dimension (d_model)
    num_experts   : total number of expert FFNs
    top_k         : how many experts are activated per token (sparse routing)
    mlp_ratio     : inner-dim multiplier for each expert
    aux_loss_coef : weight of the load-balancing auxiliary loss
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int = 8,
        top_k: int = 2,
        mlp_ratio: int = 2,
        aux_loss_coef: float = 0.01,
    ):
        super().__init__()
        assert top_k <= num_experts, "top_k must be ≤ num_experts"
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_coef = aux_loss_coef

        # Gating network: maps each token to a distribution over experts
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

        # Parallel expert FFNs
        self.experts = nn.ModuleList([
            ExpertFFN(hidden_size, mlp_ratio) for _ in range(num_experts)
        ])

    def _load_balance_loss(
        self,
        gate_probs: torch.Tensor,   # (num_tokens, num_experts)
        dispatch_mask: torch.Tensor  # (num_tokens, num_experts) — binary, one-hot for each top-k
    ) -> torch.Tensor:
        """
        Switch Transformer auxiliary loss.
        Minimises the inner product of fraction-of-tokens-per-expert and
        fraction-of-probability-per-expert, encouraging uniform routing.
        """
        num_tokens = gate_probs.size(0)
        # Fraction of tokens dispatched to each expert
        tokens_per_expert = dispatch_mask.float().sum(0) / num_tokens   # (E,)
        # Average gate probability for each expert
        prob_per_expert = gate_probs.mean(0)                             # (E,)
        # Load balancing loss (scaled by num_experts so it's O(1))
        loss = self.num_experts * (tokens_per_expert * prob_per_expert).sum()
        return self.aux_loss_coef * loss

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : (batch_or_seq, hidden_size)

        Returns
        -------
        output   : (batch_or_seq, hidden_size)
        aux_loss : scalar tensor (load-balancing penalty)
        """
        original_shape = x.shape
        # Flatten to 2-D if needed (handles (B, L, H) inputs)
        if x.dim() > 2:
            x_flat = x.reshape(-1, self.hidden_size)
        else:
            x_flat = x

        num_tokens = x_flat.size(0)

        # Gate logits + soft probabilities
        gate_logits = self.gate(x_flat)                         # (N, E)
        gate_probs = F.softmax(gate_logits, dim=-1)             # (N, E)

        # Select top-k experts per token
        topk_vals, topk_idx = torch.topk(gate_probs, self.top_k, dim=-1)   # (N, k)

        # Normalise the selected weights so they sum to 1 per token
        topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)

        # Build dispatch mask for aux loss: (N, E) binary
        dispatch_mask = torch.zeros_like(gate_probs, dtype=torch.bool)
        dispatch_mask.scatter_(1, topk_idx, True)

        # Compute output as weighted sum of active experts
        output = torch.zeros_like(x_flat)
        for k in range(self.top_k):
            expert_ids = topk_idx[:, k]          # (N,) — which expert for slot k
            weights_k = topk_weights[:, k]       # (N,) — weight for that expert

            for e_id in range(self.num_experts):
                token_mask = (expert_ids == e_id)
                if token_mask.sum() == 0:
                    continue
                tokens_e = x_flat[token_mask]                        # (n_e, H)
                expert_out = self.experts[e_id](tokens_e)            # (n_e, H)
                output[token_mask] += weights_k[token_mask].unsqueeze(-1) * expert_out

        aux_loss = self._load_balance_loss(gate_probs, dispatch_mask)

        # Reshape back to original shape
        output = output.reshape(original_shape)
        return output, aux_loss

    def get_expert_utilization(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a (num_experts,) tensor with the fraction of tokens
        routed to each expert. Useful for analysis / visualisation.
        """
        x_flat = x.reshape(-1, self.hidden_size)
        gate_logits = self.gate(x_flat)
        gate_probs = F.softmax(gate_logits, dim=-1)
        _, topk_idx = torch.topk(gate_probs, self.top_k, dim=-1)
        counts = torch.zeros(self.num_experts, device=x.device)
        for k in range(self.top_k):
            counts += torch.bincount(topk_idx[:, k], minlength=self.num_experts).float()
        return counts / (x_flat.size(0) * self.top_k)
