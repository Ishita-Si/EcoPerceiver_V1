"""
Synthetic dataset that mimics the EcoPerceiverBatch interface.
Used when no real CarbonSense SQL database is available (CPU / demo runs).
Generates physically plausible synthetic carbon flux data.
"""
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional
from ecoperceiver.constants import EC_PREDICTORS, GEO_PREDICTORS, IGBP_CODES
from ecoperceiver.dataset import EcoPerceiverBatch, EcoPerceiverLoaderConfig


# Physical / seasonal signal parameters per biome
BIOME_PARAMS = {
    'ENF': dict(nee_amp=3.0, gpp_amp=5.0, reco_amp=2.5, nee_bias=0.5),
    'DBF': dict(nee_amp=4.0, gpp_amp=8.0, reco_amp=3.5, nee_bias=0.3),
    'MF':  dict(nee_amp=3.5, gpp_amp=7.0, reco_amp=3.0, nee_bias=0.4),
    'WET': dict(nee_amp=1.5, gpp_amp=3.0, reco_amp=2.8, nee_bias=1.2),
    'CRO': dict(nee_amp=5.0, gpp_amp=10.0, reco_amp=4.0, nee_bias=-0.5),
    'GRA': dict(nee_amp=2.5, gpp_amp=5.5, reco_amp=2.8, nee_bias=0.2),
    'SAV': dict(nee_amp=2.0, gpp_amp=4.0, reco_amp=3.0, nee_bias=0.8),
    'EBF': dict(nee_amp=2.0, gpp_amp=6.0, reco_amp=4.5, nee_bias=-0.3),
    'OSH': dict(nee_amp=1.5, gpp_amp=3.0, reco_amp=2.5, nee_bias=0.5),
    'CSH': dict(nee_amp=1.8, gpp_amp=3.5, reco_amp=2.7, nee_bias=0.4),
    'WSA': dict(nee_amp=2.2, gpp_amp=4.5, reco_amp=3.2, nee_bias=0.6),
    'DNF': dict(nee_amp=1.2, gpp_amp=2.5, reco_amp=1.8, nee_bias=0.9),
}
DEFAULT_BIOME = dict(nee_amp=2.0, gpp_amp=4.0, reco_amp=2.5, nee_bias=0.5)


def _make_ec_window(context_length: int, doy_start: int, tod_start: int,
                    lat: float, biome: str, rng: np.random.Generator) -> np.ndarray:
    """
    Generate a (context_length, len(EC_PREDICTORS)) array of synthetic
    meteorological / EC predictor values that are normalised to [-1, 1].
    """
    T = context_length
    t = np.arange(T, dtype=np.float32)

    # DOY / TOD cycling (normalised)
    doy = ((doy_start + t / 2) % 365) / 182.5 - 1.0          # maps 0-365 -> -1..1
    tod = ((tod_start + t) % 24) / 12.0 - 1.0                 # maps 0-24 -> -1..1

    # Solar radiation follows a diurnal sine
    solar = np.clip(np.sin(np.pi * ((tod_start + t) % 24) / 12.0), 0, 1).astype(np.float32)
    seasonal = np.cos(2 * np.pi * (doy_start + t / 2) / 365).astype(np.float32)

    # Temperature: seasonal + diurnal + noise
    ta = (20 * np.abs(lat) / 90.0) * seasonal + 5 * solar + rng.normal(0, 1, T)
    ta = np.clip(ta, -80, 80) / 80.0

    # Build full predictor array, most set to noise; key ones physically motivated
    arr = rng.normal(0, 0.1, (T, len(EC_PREDICTORS))).astype(np.float32)
    col = {v: i for i, v in enumerate(EC_PREDICTORS)}

    arr[:, col['DOY']] = doy
    arr[:, col['TOD']] = tod
    arr[:, col['TA']] = ta
    arr[:, col['SW_IN']] = solar
    arr[:, col['SW_IN_POT']] = solar * 1.1
    arr[:, col['RH']] = np.clip(0.6 + 0.3 * seasonal + rng.normal(0, 0.05, T), 0, 1)
    arr[:, col['VPD']] = np.clip(0.3 - 0.2 * seasonal + 0.1 * rng.normal(0, 0.1, T), 0, 1)
    arr[:, col['NETRAD']] = solar * 0.8 + rng.normal(0, 0.05, T)
    arr[:, col['CO2']] = 0.5 + rng.normal(0, 0.02, T)   # ~400 ppm normalised

    # Randomly drop ~20% of entries to mimic real missing data
    missing_mask = rng.random((T, len(EC_PREDICTORS))) < 0.20
    arr[missing_mask] = np.nan

    return arr


def _make_targets(context_length: int, doy_start: int, tod_start: int,
                  biome: str, rng: np.random.Generator) -> np.ndarray:
    """
    Generate (context_length, 3) target array for (NEE, GPP_DT, RECO_DT).
    Uses simple diurnal / seasonal physics so the physics loss has meaning.
    """
    T = context_length
    t = np.arange(T, dtype=np.float32)
    bp = BIOME_PARAMS.get(biome, DEFAULT_BIOME)

    seasonal = np.cos(2 * np.pi * (doy_start + t / 2) / 365).astype(np.float32)
    solar = np.clip(np.sin(np.pi * ((tod_start + t) % 24) / 12.0), 0, 1).astype(np.float32)

    gpp = bp['gpp_amp'] * solar * np.clip(1 - seasonal * 0.5, 0.1, 1.5) + rng.normal(0, 0.3, T)
    gpp = np.clip(gpp, 0, None).astype(np.float32)

    reco = bp['reco_amp'] * (0.5 + 0.5 * np.abs(seasonal)) + rng.normal(0, 0.2, T)
    reco = np.clip(reco, 0, None).astype(np.float32)

    nee = reco - gpp + bp['nee_bias'] + rng.normal(0, 0.2, T)
    nee = nee.astype(np.float32)

    # Randomly mask ~15% of targets
    targets = np.stack([nee, gpp, reco], axis=1)  # (T, 3)
    missing = rng.random(targets.shape) < 0.15
    targets[missing] = np.nan

    return targets


class SyntheticCarbonDataset(Dataset):
    """
    Generates synthetic carbon flux samples on the fly.
    No files required — works entirely in memory.

    Parameters
    ----------
    num_samples  : total number of samples to generate
    config       : EcoPerceiverLoaderConfig (context_length etc. read from here)
    seed         : random seed for reproducibility
    biomes       : list of IGBP codes to cycle through (defaults to common ones)
    """

    COMMON_BIOMES = ['ENF', 'DBF', 'MF', 'WET', 'CRO', 'GRA', 'SAV', 'EBF']
    SITE_NAMES = [f'SYN-{i:03d}' for i in range(50)]

    def __init__(self,
                 num_samples: int,
                 config: EcoPerceiverLoaderConfig,
                 seed: int = 42,
                 biomes=None):
        self.num_samples = num_samples
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.biomes = biomes or self.COMMON_BIOMES

        # Pre-sample metadata so __getitem__ is deterministic
        n = num_samples
        self._biome_idx = self.rng.integers(0, len(self.biomes), n)
        self._site_idx = self.rng.integers(0, len(self.SITE_NAMES), n)
        self._doy = self.rng.integers(1, 366, n)
        self._tod = self.rng.integers(0, 24, n)
        self._lat = self.rng.uniform(-70, 70, n)
        self._lon = self.rng.uniform(-180, 180, n)
        self._elev = self.rng.uniform(0, 3000, n)
        self._seeds = self.rng.integers(0, 2**31, n)

        self.predictor_columns = EC_PREDICTORS
        self.target_columns = tuple(self.config.targets)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        rng = np.random.default_rng(int(self._seeds[idx]))
        biome = self.biomes[int(self._biome_idx[idx])]
        site = self.SITE_NAMES[int(self._site_idx[idx])]
        doy = int(self._doy[idx])
        tod = int(self._tod[idx])
        lat = float(self._lat[idx])
        lon = float(self._lon[idx])
        elev = float(self._elev[idx])

        ec_arr = _make_ec_window(self.config.context_length, doy, tod, lat, biome, rng)
        tgt_arr = _make_targets(self.config.context_length, doy, tod, biome, rng)

        # Keep only requested targets (in order)
        all_targets = ('NEE', 'GPP_DT', 'RECO_DT')
        target_indices = [all_targets.index(t) for t in self.config.targets if t in all_targets]
        tgt_arr = tgt_arr[:, target_indices]

        ec_tensor = torch.tensor(ec_arr, dtype=torch.float32)
        tgt_tensor = torch.tensor(tgt_arr, dtype=torch.float32)
        aux_tensor = torch.tensor([lat / 180.0, lon / 180.0, elev / 8000.0], dtype=torch.float32)

        timestamps = [f'{doy:03d}{(tod + i) % 24:02d}0000' for i in range(self.config.context_length)]

        return (site, biome, timestamps,
                self.predictor_columns, ec_tensor,
                ('lat', 'lon', 'elev'), aux_tensor,
                (), (), (),   # no MODIS / phenocam
                self.config.targets, tgt_tensor)

    def collate_fn(self, batch):
        sites, igbp, ts, preds, pred_data, aux, aux_data, modis, ph_ir, ph_rgb, targs, targ_data = zip(*batch)
        preds = preds[0]
        targs = targs[0]
        aux_col = aux[0]
        pred_data = torch.stack(pred_data, dim=0)
        targ_data = torch.stack(targ_data, dim=0)
        aux_data = torch.stack(aux_data, dim=0)
        B = pred_data.shape[0]
        empty = tuple(() for _ in range(B))
        return EcoPerceiverBatch(
            sites=sites,
            igbp=igbp,
            timestamps=ts,
            predictor_columns=preds,
            predictor_values=pred_data,
            aux_columns=aux_col,
            aux_values=aux_data,
            modis=empty,
            phenocam_ir=empty,
            phenocam_rgb=empty,
            target_columns=targs,
            target_values=targ_data,
        )
