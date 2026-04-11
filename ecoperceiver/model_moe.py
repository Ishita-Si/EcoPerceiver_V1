"""
EcoPerceiverMoE — EcoPerceiver with Sparse MoE FFN layers.

The architecture mirrors EcoPerceiver exactly except that self-attention ('s')
layers use a MoEAttentionLayer whose FFN is replaced by SparseMoEFFN.
Cross-attention ('c') and windowed-cross-attention ('w') layers are unchanged
because specialisation should happen in the latent reasoning pass, not in the
input reading pass.

The model returns a (slightly extended) EcoPerceiverOutput that also carries
the accumulated MoE auxiliary loss so the training loop can add it.
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple
from dataclasses import dataclass
from einops import rearrange

from ecoperceiver.components import (
    EcoPerceiverConfig,
    AttentionLayer,
    MultiheadAttentionBlock,
    ECInputModule,
    GeoInputModule,
    IGBPInputModule,
    ModisLinearInputModule,
    PhenocamRGBInputModule,
    FluxLinearOutputModule,
    EcoPerceiverOutput,
)
from ecoperceiver.moe import SparseMoEFFN


# ---------------------------------------------------------------------------
# MoE-augmented attention layer  (used for 's' layers only)
# ---------------------------------------------------------------------------

class MoEAttentionLayer(nn.Module):
    """
    Pre-LN attention layer whose FFN is replaced with SparseMoEFFN.
    API is identical to AttentionLayer so it can be used as a drop-in.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_experts: int = 8,
        top_k: int = 2,
        mlp_ratio: int = 2,
        aux_loss_coef: float = 0.01,
        kv_hidden_size: Optional[int] = None,
        eps: float = 1e-12,
    ):
        super().__init__()
        self.layernorm_1 = nn.LayerNorm(hidden_size, eps=eps)
        self.attention = MultiheadAttentionBlock(
            hidden_size, num_heads, kv_hidden_size=kv_hidden_size
        )
        self.layernorm_2 = nn.LayerNorm(hidden_size, eps=eps)
        self.moe_ffn = SparseMoEFFN(
            hidden_size=hidden_size,
            num_experts=num_experts,
            top_k=top_k,
            mlp_ratio=mlp_ratio,
            aux_loss_coef=aux_loss_coef,
        )

    def forward(
        self,
        q_states: torch.Tensor,
        kv_states: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        Returns (output, attention_weights, aux_loss)
        aux_loss is the MoE load-balancing penalty (scalar tensor).
        """
        if kv_states is None:
            kv_states = q_states

        # Self-attention sub-layer
        residual = q_states
        h = self.layernorm_1(q_states)
        h, att = self.attention(h, kv_states, mask=mask)
        h = h + residual

        # MoE FFN sub-layer
        residual = h
        h = self.layernorm_2(h)
        h, aux_loss = self.moe_ffn(h)
        h = h + residual

        return h, att if output_attentions else None, aux_loss


# ---------------------------------------------------------------------------
# EcoPerceiverMoE
# ---------------------------------------------------------------------------

@dataclass
class MoEConfig:
    """Extra hyperparameters for the MoE extension."""
    num_experts: int = 8
    top_k: int = 2
    aux_loss_coef: float = 0.01


class EcoPerceiverMoE(nn.Module):
    """
    EcoPerceiver with Sparse MoE FFN in self-attention layers.

    Parameters
    ----------
    config     : EcoPerceiverConfig  (same as baseline)
    moe_config : MoEConfig           (MoE-specific hyperparams)
    pretrained_path : optional ResNet18 weights for PhenoCam encoder
    """

    def __init__(
        self,
        config: EcoPerceiverConfig,
        moe_config: Optional[MoEConfig] = None,
        pretrained_path: Optional[str] = None,
    ):
        super().__init__()
        if pretrained_path is not None:
            config.pretrained_path = pretrained_path
        self.config = config
        self.moe_config = moe_config or MoEConfig()

        # Input modules (unchanged from baseline)
        self.windowed_modules = nn.ModuleList([ECInputModule(config)])
        self.auxiliary_modules = nn.ModuleList([
            ModisLinearInputModule(config),
            GeoInputModule(config),
            IGBPInputModule(config),
            PhenocamRGBInputModule(config),
        ])
        self.modality_dropout = nn.Dropout(p=config.obs_dropout)

        self.input_hidden_dim = 2 * config.num_frequencies + config.input_embedding_dim
        self.latent_embeddings = nn.Embedding(config.context_length, config.latent_space_dim)

        # Build layer stack
        self.layers = nn.ModuleList(self._build_layers())
        self.layer_types = list(config.layers)   # 'w', 'c', 's'

        # Output module (unchanged)
        self.output_module = FluxLinearOutputModule(config)

        # Weight init
        self.apply(self._init_weights)

    def _build_layers(self):
        """
        Build layer stack.  's' layers get MoEAttentionLayer;
        'w' / 'c' layers get standard AttentionLayer.
        Weight-sharing is applied separately for 'w' and 'c'.
        """
        cfg = self.config
        mc = self.moe_config
        IH = self.input_hidden_dim

        if cfg.weight_sharing:
            w_layer = AttentionLayer(cfg.latent_space_dim, cfg.num_heads, cfg.mlp_ratio, kv_hidden_size=IH)
            c_layer = AttentionLayer(cfg.latent_space_dim, cfg.num_heads, cfg.mlp_ratio, kv_hidden_size=IH)
        else:
            w_layer = c_layer = None

        layers = []
        for lt in cfg.layers:
            if lt == 'w':
                layers.append(w_layer if cfg.weight_sharing else
                               AttentionLayer(cfg.latent_space_dim, cfg.num_heads, cfg.mlp_ratio, kv_hidden_size=IH))
            elif lt == 'c':
                layers.append(c_layer if cfg.weight_sharing else
                               AttentionLayer(cfg.latent_space_dim, cfg.num_heads, cfg.mlp_ratio, kv_hidden_size=IH))
            else:  # 's' — MoE FFN
                layers.append(MoEAttentionLayer(
                    hidden_size=cfg.latent_space_dim,
                    num_heads=cfg.num_heads,
                    num_experts=mc.num_experts,
                    top_k=mc.top_k,
                    mlp_ratio=cfg.mlp_ratio,
                    aux_loss_coef=mc.aux_loss_coef,
                ))
        return layers

    @staticmethod
    def _init_weights(module):
        if hasattr(module, '_skip_init') and module._skip_init:
            return
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, (nn.LayerNorm,)):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _collect_inputs(self, batch, modules):
        """Run a list of input modules and concatenate non-None outputs."""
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

    def forward(self, batch) -> EcoPerceiverOutput:
        device = self.latent_embeddings.weight.device

        # Windowed (per-timestep) inputs
        windowed_input, windowed_mask = self._collect_inputs(batch, self.windowed_modules)

        # Auxiliary inputs
        aux_input, aux_mask = self._collect_inputs(batch, self.auxiliary_modules)

        B, L, _ = batch.predictor_values.shape
        hidden = self.latent_embeddings.weight.unsqueeze(0).expand(B, -1, -1).clone()

        total_aux_loss = torch.tensor(0.0, device=device)

        for i, lt in enumerate(self.layer_types):
            layer = self.layers[i]

            if lt == 'w' and windowed_input is not None:
                # Windowed cross-attention: each latent position attends to its
                # corresponding timestep's predictor tokens
                hidden_flat = rearrange(hidden, 'B L H -> (B L) H').unsqueeze(1)
                h_out, _ = layer(hidden_flat, windowed_input, mask=windowed_mask)
                hidden = rearrange(h_out.squeeze(1), '(B L) H -> B L H', B=B, L=L)

            elif lt == 'c' and aux_input is not None:
                hidden, _ = layer(hidden, aux_input, mask=aux_mask)

            else:  # 's' — self-attention with MoE FFN
                if isinstance(layer, MoEAttentionLayer):
                    hidden, _, aux_loss = layer(hidden)
                    total_aux_loss = total_aux_loss + aux_loss
                else:
                    hidden, _ = layer(hidden)

        result = self.output_module(hidden, batch)

        # Add MoE aux loss to the main loss
        if result.loss is not None:
            combined_loss = result.loss + total_aux_loss
        else:
            combined_loss = total_aux_loss.unsqueeze(0) if total_aux_loss > 0 else None

        return EcoPerceiverOutput(
            flux_labels=result.flux_labels,
            predictions=result.predictions,
            ground_truth=result.ground_truth,
            loss=combined_loss,
        )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_expert_utilization(self, batch) -> dict:
        """
        Returns per-layer expert utilisation fractions (for analysis).
        Only meaningful for 's' layers.
        """
        device = self.latent_embeddings.weight.device
        B, L, _ = batch.predictor_values.shape
        hidden = self.latent_embeddings.weight.unsqueeze(0).expand(B, -1, -1).clone()

        windowed_input, windowed_mask = self._collect_inputs(batch, self.windowed_modules)
        aux_input, aux_mask = self._collect_inputs(batch, self.auxiliary_modules)

        utilization = {}
        for i, lt in enumerate(self.layer_types):
            layer = self.layers[i]
            if lt == 'w' and windowed_input is not None:
                hidden_flat = rearrange(hidden, 'B L H -> (B L) H').unsqueeze(1)
                h_out, _ = layer(hidden_flat, windowed_input, mask=windowed_mask)
                hidden = rearrange(h_out.squeeze(1), '(B L) H -> B L H', B=B, L=L)
            elif lt == 'c' and aux_input is not None:
                hidden, _ = layer(hidden, aux_input, mask=aux_mask)
            else:
                if isinstance(layer, MoEAttentionLayer):
                    util = layer.moe_ffn.get_expert_utilization(hidden)
                    utilization[f'layer_{i}'] = util.detach().cpu().numpy()
                    hidden, _, _ = layer(hidden)
                else:
                    hidden, _ = layer(hidden)

        return utilization
