"""
Original EcoPerceiver components — kept intact for fair comparison.
The MoE model imports these directly; only the FFN inside self-attention
layers is swapped out in model_moe.py.
"""
import math
import torch
from torch import nn
from typing import Optional, Tuple, List
from einops import rearrange
import numpy as np
from collections import OrderedDict
from dataclasses import dataclass, field
from ecoperceiver.constants import EC_PREDICTORS, GEO_PREDICTORS, IGBP_CODES


@dataclass
class EcoPerceiverConfig:
    latent_space_dim: int = 64
    num_frequencies: int = 8
    input_embedding_dim: int = 16
    context_length: int = 16
    num_heads: int = 4
    mlp_ratio: int = 2
    obs_dropout: float = 0.1
    weight_sharing: bool = True
    layers: str = 'wcswcs'      # compact default for CPU
    targets: Tuple = field(default_factory=lambda: ('NEE', 'GPP_DT', 'RECO_DT'))
    allowable_ec_predictors: List[str] = field(default_factory=lambda: list(EC_PREDICTORS))
    modis_channels: int = 9
    modis_resolution: Tuple = (8, 8)
    mask_ratio: float = 0.3
    allowable_geo_predictors: List[str] = field(default_factory=lambda: list(GEO_PREDICTORS))
    num_tokens_per_image: int = 4
    cnn_model: str = 'resnet18'
    pretrained_path: Optional[str] = None


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------

class GELUActivation(nn.Module):
    def __init__(self):
        super().__init__()
        self.act = nn.functional.gelu

    def forward(self, x):
        return self.act(x)


class ClassInstantier(OrderedDict):
    def __getitem__(self, key):
        content = super().__getitem__(key)
        cls, kwargs = content if isinstance(content, tuple) else (content, {})
        return cls(**kwargs)


ACT2CLS = {
    "gelu": GELUActivation,
    "relu": nn.ReLU,
    "sigmoid": nn.Sigmoid,
    "tanh": nn.Tanh,
}
ACT2FN = ClassInstantier(ACT2CLS)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

class MultiheadAttentionBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, kv_hidden_size=None,
                 qkv_bias=True, attention_dropout_prob=0.0, hidden_dropout_prob=0.0):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size {hidden_size} not divisible by num_heads {num_heads}")
        self.hidden_size = hidden_size
        self.kv_hidden_size = hidden_size if kv_hidden_size is None else kv_hidden_size
        self.num_attention_heads = num_heads
        self.attention_head_size = hidden_size // num_heads
        self.all_head_size = hidden_size

        self.query = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.key = nn.Linear(self.kv_hidden_size, hidden_size, bias=qkv_bias)
        self.value = nn.Linear(self.kv_hidden_size, hidden_size, bias=qkv_bias)
        self.attention_dropout = nn.Dropout(attention_dropout_prob)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.hidden_dropout = nn.Dropout(hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_shape = x.shape[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(new_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, q_states, kv_states, mask=None):
        Q = self.transpose_for_scores(self.query(q_states))
        K = self.transpose_for_scores(self.key(kv_states))
        V = self.transpose_for_scores(self.value(kv_states))
        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.attention_head_size)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1), float('-inf'))
        probs = nn.functional.softmax(scores, dim=-1)
        probs = self.attention_dropout(probs)
        ctx = torch.matmul(probs, V)
        ctx = ctx.permute(0, 2, 1, 3).contiguous()
        ctx = ctx.view(ctx.shape[:-2] + (self.hidden_size,))
        out = self.dense(ctx)
        out = self.hidden_dropout(out)
        return out, probs


class AttentionLayer(nn.Module):
    """Standard pre-LN attention layer (used in baseline model)."""
    def __init__(self, hidden_size, num_heads, mlp_ratio, kv_hidden_size=None,
                 activation='gelu', eps=1e-12):
        super().__init__()
        self.layernorm_1 = nn.LayerNorm(hidden_size, eps=eps)
        self.attention = MultiheadAttentionBlock(
            hidden_size, num_heads, kv_hidden_size=kv_hidden_size
        )
        self.layernorm_2 = nn.LayerNorm(hidden_size, eps=eps)
        act = ACT2FN[activation]
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, mlp_ratio * hidden_size),
            act,
            nn.Linear(mlp_ratio * hidden_size, hidden_size),
        )
        self.dropout = nn.Dropout(0.0)

    def forward(self, q_states, kv_states=None, mask=None, output_attentions=False):
        if kv_states is None:
            kv_states = q_states
        residual = q_states
        h = self.layernorm_1(q_states)
        h, att = self.attention(h, kv_states, mask=mask)
        h = h + residual
        residual = h
        h = self.layernorm_2(h)
        h = self.ffn(h)
        h = self.dropout(h)
        h = h + residual
        return h, att if output_attentions else None


# ---------------------------------------------------------------------------
# Fourier Features
# ---------------------------------------------------------------------------

class FourierFeatureMapping(nn.Module):
    def __init__(self, num_frequencies):
        super().__init__()
        self.num_frequencies = num_frequencies

    def forward(self, values):
        freqs = torch.arange(self.num_frequencies, device=values.device, dtype=values.dtype)
        freqs = torch.pi * 2 ** freqs
        enc = freqs * values.unsqueeze(-1)
        return torch.cat([torch.sin(enc), torch.cos(enc)], dim=-1)


# ---------------------------------------------------------------------------
# Input Modules
# ---------------------------------------------------------------------------

class ECInputModule(nn.Module):
    def __init__(self, config: EcoPerceiverConfig):
        super().__init__()
        self.config = config
        self.fourier = FourierFeatureMapping(config.num_frequencies)
        self.allowable_vars = list(config.allowable_ec_predictors)
        self.embeddings = nn.Embedding(len(self.allowable_vars), config.input_embedding_dim)

    def _filter_nan_vars(self, input_vars, ec_data):
        keep_vars, keep_idx = [], []
        for i, v in enumerate(input_vars):
            if (~ec_data[:, :, i].isnan()).sum() > 0:
                keep_vars.append(v)
                keep_idx.append(i)
        if not keep_idx:
            return [], ec_data[:, :, :0]
        idx_t = torch.tensor(keep_idx, dtype=torch.long, device=ec_data.device)
        return keep_vars, torch.index_select(ec_data, -1, idx_t)

    def forward(self, batch):
        device = self.embeddings.weight.device
        input_vars = list(batch.predictor_columns)
        ec_data = batch.predictor_values.to(device)
        emb_map = {v: self.embeddings.weight[i] for i, v in enumerate(self.allowable_vars)}

        keep_vars, ec_data = self._filter_nan_vars(input_vars, ec_data)
        if not keep_vars:
            B, L = batch.predictor_values.shape[:2]
            dummy = torch.zeros(B * L, 1, 2 * self.config.num_frequencies + self.config.input_embedding_dim, device=device)
            mask = torch.ones(B * L, 1, 1, dtype=torch.bool, device=device)
            return dummy, mask

        B, L, _ = ec_data.shape
        mask = ec_data.isnan()
        fourier = self.fourier(ec_data)
        embeddings = torch.stack([emb_map[v] for v in keep_vars]).unsqueeze(0).unsqueeze(0).repeat(B, L, 1, 1)
        output = torch.cat([fourier, embeddings], dim=-1)
        output = rearrange(output, 'B L P IH -> (B L) P IH')
        mask = rearrange(mask, 'B L P -> (B L) P').unsqueeze(1)
        output = output.nan_to_num(0.0)
        return output, mask


class GeoInputModule(nn.Module):
    def __init__(self, config: EcoPerceiverConfig):
        super().__init__()
        self.config = config
        self.fourier = FourierFeatureMapping(config.num_frequencies)
        self.allowable_vars = list(config.allowable_geo_predictors)
        self.embeddings = nn.Embedding(len(self.allowable_vars), config.input_embedding_dim)

    def _filter_nan_vars(self, input_vars, aux_data):
        keep_vars, keep_idx = [], []
        for i, v in enumerate(input_vars):
            if (~aux_data[:, i].isnan()).sum() > 0:
                keep_vars.append(v)
                keep_idx.append(i)
        if not keep_idx:
            return [], aux_data[:, :0]
        idx_t = torch.tensor(keep_idx, dtype=torch.long, device=aux_data.device)
        return keep_vars, torch.index_select(aux_data, -1, idx_t)

    def forward(self, batch):
        device = self.embeddings.weight.device
        emb_map = {v: self.embeddings.weight[i] for i, v in enumerate(self.allowable_vars)}
        input_vars = list(batch.aux_columns)
        aux_data = batch.aux_values.to(device)
        B, L, _ = batch.predictor_values.shape

        keep_vars, aux_data = self._filter_nan_vars(input_vars, aux_data)
        if not keep_vars:
            dummy = torch.zeros(B, 1, 2 * self.config.num_frequencies + self.config.input_embedding_dim, device=device)
            mask = torch.ones(B, L, 1, dtype=torch.bool, device=device)
            return dummy, mask

        mask = aux_data.isnan()
        fourier = self.fourier(aux_data)
        embeddings = torch.stack([emb_map[v] for v in keep_vars]).unsqueeze(0).repeat(B, 1, 1)
        output = torch.cat([fourier, embeddings], dim=-1)
        mask = mask.unsqueeze(1).repeat(1, L, 1)
        output = output.nan_to_num(0.0)
        return output, mask


class IGBPInputModule(nn.Module):
    def __init__(self, config: EcoPerceiverConfig):
        super().__init__()
        self.config = config
        self.allowable_vars = list(IGBP_CODES)
        self.embedding_length = 2 * config.num_frequencies + config.input_embedding_dim
        self.embeddings = nn.Embedding(len(self.allowable_vars), self.embedding_length)

    def forward(self, batch):
        device = self.embeddings.weight.device
        emb_map = {v: self.embeddings.weight[i] for i, v in enumerate(self.allowable_vars)}
        codes = batch.igbp
        B, L, _ = batch.predictor_values.shape
        embeddings = torch.zeros((B, 1, self.embedding_length), device=device)
        mask = torch.zeros((B, L, 1), dtype=torch.bool, device=device)
        for i, code in enumerate(codes):
            if code in self.allowable_vars:
                embeddings[i, :, :] = emb_map[code]
            else:
                mask[i, :, :] = True
        return embeddings, mask


class ModisLinearInputModule(nn.Module):
    """Stub: returns None when no MODIS data available."""
    def __init__(self, config: EcoPerceiverConfig):
        super().__init__()
        self.config = config
        h, w = config.modis_resolution
        self.num_pixels = h * w
        self.channels = config.modis_channels
        self.hidden_size = config.num_frequencies * 2
        self.spectral_projection = nn.ModuleList(
            [nn.Linear(self.num_pixels, self.hidden_size) for _ in range(self.channels)]
        )
        self.spectral_embeddings = nn.Embedding(self.channels, config.input_embedding_dim)
        self.mask_ratio = config.mask_ratio
        self.image_placeholder = nn.Parameter(
            torch.zeros(self.channels, self.num_pixels), requires_grad=False
        )

    def _generate_mask(self, sample):
        if len(sample) == 0:
            return torch.ones(self.channels, dtype=torch.bool)
        img = sample[0]
        mask = []
        for i in range(self.channels):
            ratio_nan = (img[i] < 0.0).float().mean()
            mask.append(ratio_nan > self.mask_ratio)
        return torch.tensor(mask, dtype=torch.bool)

    def forward(self, batch):
        modis_data = batch.modis
        device = self.spectral_embeddings.weight.device
        B, L, _ = batch.predictor_values.shape

        images, masks = [], []
        for sample in modis_data:
            masks.append(self._generate_mask(sample))
            if len(sample) == 0:
                images.append(self.image_placeholder)
            else:
                images.append(rearrange(sample[0].to(device), 'C H W -> C (H W)'))

        mask = torch.stack(masks).to(device)
        if (~mask).sum() == 0:
            return None, None
        mask = mask.unsqueeze(1).repeat(1, L, 1)

        images = torch.stack(images)
        projected = [proj(images[:, i, :]) for i, proj in enumerate(self.spectral_projection)]
        projected_images = torch.stack(projected, dim=1)
        embeddings = self.spectral_embeddings.weight.unsqueeze(0).repeat(B, 1, 1)
        output = torch.cat([projected_images, embeddings], dim=-1)
        return output, mask


class PhenocamRGBInputModule(nn.Module):
    """Stub: returns None when no PhenoCam data available."""
    def __init__(self, config: EcoPerceiverConfig):
        super().__init__()
        self.config = config
        self.encoding_length = config.num_frequencies * 2
        resnet_output_size = 512

        try:
            from torchvision.models import resnet18, ResNet18_Weights
            if config.pretrained_path:
                from torchvision.models import resnet18 as _r18
                import torch as _t
                model = _r18(weights=None)
                model.load_state_dict(_t.load(config.pretrained_path, map_location='cpu'))
            else:
                model = resnet18(weights=ResNet18_Weights.DEFAULT)
            self.cnn = nn.Sequential(*(list(model.children())[:-1]))
            self.cnn._skip_init = True
        except Exception:
            self.cnn = None

        self.embeddings = nn.Embedding(config.num_tokens_per_image, config.input_embedding_dim)
        self.fc = nn.Linear(
            resnet_output_size,
            self.encoding_length * config.num_tokens_per_image
        )

    def forward(self, batch):
        if self.cnn is None:
            return None, None
        device = self.embeddings.weight.device
        phenocam_data = batch.phenocam_rgb
        B, L, _ = batch.predictor_values.shape
        valid_samples = [i for i, s in enumerate(phenocam_data) if len(s) > 0]
        if not valid_samples:
            return None, None
        cnn_input = torch.stack([phenocam_data[i][0] for i in valid_samples], dim=0).to(device)
        hidden = self.cnn(cnn_input).squeeze(2, 3)
        hidden = self.fc(hidden)
        hidden = rearrange(hidden, 'B (T H) -> B T H',
                           T=self.config.num_tokens_per_image, H=self.encoding_length)
        embeddings = self.embeddings.weight.unsqueeze(0).repeat(len(valid_samples), 1, 1)
        output = torch.cat([hidden, embeddings], dim=-1)
        T = self.config.num_tokens_per_image
        IH = self.encoding_length + self.config.input_embedding_dim
        full_output = torch.zeros((B, T, IH), device=device)
        mask = torch.ones((B, L, T), dtype=torch.bool, device=device)
        for op_i, full_i in enumerate(valid_samples):
            full_output[full_i] = output[op_i]
            mask[full_i] = False
        return full_output, mask


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

from dataclasses import dataclass as _dc


@_dc
class EcoPerceiverOutput:
    flux_labels: Tuple
    predictions: torch.Tensor
    ground_truth: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None


class FluxLinearOutputModule(nn.Module):
    def __init__(self, config: EcoPerceiverConfig):
        super().__init__()
        self.config = config
        self.allowable_vars = list(config.targets)
        self.fc = nn.ModuleDict({
            v: nn.Linear(config.latent_space_dim, 1) for v in self.allowable_vars
        })

    def mse_loss(self, pred, gt):
        if gt.isnan().all():
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype, requires_grad=True)
        valid = ~gt.isnan()
        loss = ((pred[valid] - gt[valid]) ** 2).mean()
        if not torch.isfinite(loss):
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype, requires_grad=True)
        return loss.unsqueeze(0)

    def forward(self, hidden, batch):
        # Use last token for prediction
        if hidden.dim() == 3:
            final = hidden[:, -1, :]
        else:
            final = hidden
        preds, targets, losses = [], [], []
        for var in self.allowable_vars:
            pred = self.fc[var](final).squeeze(-1)
            preds.append(pred)
            if batch.target_values is not None and batch.target_columns is not None:
                try:
                    idx = list(batch.target_columns).index(var)
                    gt = batch.target_values[:, -1, idx].to(pred.device)
                    targets.append(gt)
                    losses.append(self.mse_loss(pred, gt))
                except ValueError:
                    targets.append(torch.full((pred.shape[0],), float('nan'), device=pred.device))

        return EcoPerceiverOutput(
            flux_labels=tuple(self.allowable_vars),
            predictions=torch.stack(preds, dim=1),
            ground_truth=torch.stack(targets, dim=1) if targets else None,
            loss=sum(losses) if losses else None,
        )
