"""
Physics-informed loss terms for carbon flux prediction.

Two constraints derived from ecosystem carbon-cycle domain knowledge:

  A) Carbon Balance:  NEE = RECO - GPP  (conservation identity)
  B) Daytime Sign:    NEE ≤ 0 during daylight hours (ecosystem is a sink)

References
----------
- Reichstein et al. (2019) Nature — deep learning for Earth system science
- Baldocchi (2003) — eddy covariance flux measurement fundamentals
- Raissi et al. (2019) — physics-informed neural networks
"""
import torch
import torch.nn as nn
from typing import Optional


class PhysicsInformedLoss(nn.Module):
    """
    Augments MSE with soft physics constraints.

    Parameters
    ----------
    alpha : weight for the Carbon Balance constraint (NEE = RECO - GPP)
    beta  : weight for the Daytime Sign constraint  (NEE ≤ 0 when SW_IN > threshold)
    sw_in_threshold : W/m² above which a timestep is considered 'daytime'
    """

    def __init__(
        self,
        alpha: float = 0.1,
        beta: float = 0.05,
        sw_in_threshold: float = 50.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.sw_in_threshold = sw_in_threshold

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_mse(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """MSE ignoring NaN ground-truth positions."""
        if gt is None or gt.isnan().all():
            return torch.tensor(0.0, device=pred.device, requires_grad=False)
        valid = ~gt.isnan()
        if valid.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=False)
        return ((pred[valid] - gt[valid]) ** 2).mean()

    # ------------------------------------------------------------------
    # Constraint A — Carbon Balance
    # ------------------------------------------------------------------

    def carbon_balance_loss(
        self,
        nee_pred: torch.Tensor,      # (B,)
        gpp_pred: torch.Tensor,      # (B,)
        reco_pred: torch.Tensor,     # (B,)
    ) -> torch.Tensor:
        """
        Penalises deviation from NEE = RECO - GPP.
        All tensors must be on the same device and have the same shape.
        """
        residual = nee_pred - (reco_pred - gpp_pred)   # should be 0
        return self.alpha * (residual ** 2).mean()

    # ------------------------------------------------------------------
    # Constraint B — Daytime Sign
    # ------------------------------------------------------------------

    def daytime_sign_loss(
        self,
        nee_pred: torch.Tensor,      # (B,)
        sw_in: Optional[torch.Tensor],  # (B,) — incoming shortwave radiation
    ) -> torch.Tensor:
        """
        Penalises positive NEE during daylight hours.
        Only applies where SW_IN is known and > threshold.
        """
        if sw_in is None:
            return torch.tensor(0.0, device=nee_pred.device)

        daytime_mask = (~sw_in.isnan()) & (sw_in > self.sw_in_threshold)
        if daytime_mask.sum() == 0:
            return torch.tensor(0.0, device=nee_pred.device)

        nee_day = nee_pred[daytime_mask]
        # One-sided penalty: only positive NEE is penalised
        penalty = torch.relu(nee_day) ** 2
        return self.beta * penalty.mean()

    # ------------------------------------------------------------------
    # Full forward
    # ------------------------------------------------------------------

    def forward(
        self,
        predictions: torch.Tensor,          # (B, num_targets)
        ground_truth: Optional[torch.Tensor],  # (B, num_targets) or None
        flux_labels: tuple,                  # e.g. ('NEE', 'GPP_DT', 'RECO_DT')
        predictor_values: torch.Tensor,      # (B, L, num_predictors)
        predictor_columns: tuple,            # EC predictor names
    ) -> dict:
        """
        Returns a dict with individual loss components and the combined total.

        Keys: 'mse', 'carbon_balance', 'daytime_sign', 'total'
        """
        device = predictions.device
        flux_labels = list(flux_labels)

        # --- Index helper ---
        def _get_pred(name):
            if name in flux_labels:
                return predictions[:, flux_labels.index(name)]
            return None

        def _get_gt(name):
            if ground_truth is None or name not in flux_labels:
                return None
            return ground_truth[:, flux_labels.index(name)]

        # --- MSE loss (sum over all targets, ignoring NaN) ---
        mse = torch.tensor(0.0, device=device)
        for i, name in enumerate(flux_labels):
            pred_i = predictions[:, i]
            gt_i = _get_gt(name)
            mse = mse + self._safe_mse(pred_i, gt_i)

        # --- Carbon Balance: NEE = RECO - GPP ---
        nee_pred = _get_pred('NEE')
        gpp_pred = _get_pred('GPP_DT')
        reco_pred = _get_pred('RECO_DT')

        cb_loss = torch.tensor(0.0, device=device)
        if nee_pred is not None and gpp_pred is not None and reco_pred is not None:
            cb_loss = self.carbon_balance_loss(nee_pred, gpp_pred, reco_pred)

        # --- Daytime Sign: NEE ≤ 0 when SW_IN > threshold ---
        dt_loss = torch.tensor(0.0, device=device)
        if nee_pred is not None:
            sw_in = None
            if 'SW_IN' in predictor_columns:
                sw_in_idx = list(predictor_columns).index('SW_IN')
                # Use last timestep's SW_IN (shape: B)
                sw_in_raw = predictor_values[:, -1, sw_in_idx]
                # De-normalise: stored as (x - 0) / 1500 ≈ fractional; actual W/m²
                sw_in = sw_in_raw * 1500.0
            dt_loss = self.daytime_sign_loss(nee_pred, sw_in)

        total = mse + cb_loss + dt_loss

        return {
            'mse': mse,
            'carbon_balance': cb_loss,
            'daytime_sign': dt_loss,
            'total': total,
        }
