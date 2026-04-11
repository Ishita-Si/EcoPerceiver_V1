import os
import numpy as np
import pandas as pd
pd.set_option('future.no_silent_downcasting', True)
import torch
import sqlite3
from pathlib import Path
from tqdm import tqdm
from typing import Tuple, Union, Optional
from dataclasses import dataclass, field
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from ecoperceiver.constants import (
    EC_PREDICTORS, EC_TARGETS, GEO_PREDICTORS, IGBP_CODES
)


@dataclass
class EcoPerceiverLoaderConfig:
    targets: Tuple[str] = field(default_factory=lambda: ('NEE', 'GPP_DT', 'RECO_DT'))
    predictors: Tuple[str] = field(default_factory=lambda: EC_PREDICTORS)
    use_modis: bool = False          # disabled by default for CPU / no-data runs
    use_phenocam: bool = False       # disabled by default
    single_image: bool = True
    context_length: int = 16        # smaller default for CPU
    aux_data: Tuple[str] = field(default_factory=lambda: GEO_PREDICTORS + ('igbp',))


@dataclass
class EcoPerceiverBatch:
    sites: Tuple[str]
    igbp: Tuple[str]
    timestamps: Tuple
    predictor_columns: Tuple[str]
    predictor_values: torch.Tensor   # (batch, context_length, num_predictors)
    aux_columns: Tuple[str]
    aux_values: torch.Tensor         # (batch, 3)
    modis: Tuple
    phenocam_ir: Tuple
    phenocam_rgb: Tuple
    target_columns: Optional[Tuple[str]] = None
    target_values: Optional[torch.Tensor] = None  # (batch, context_length, num_targets)


class EcoPerceiverDataset(Dataset):
    def __init__(self,
                 data_dir: Union[str, os.PathLike],
                 config: EcoPerceiverLoaderConfig,
                 sites=None):
        self.data_path = Path(data_dir)
        self.config = config
        self.columns = ('id', 'site', 'timestamp') + tuple(self.config.predictors) + tuple(self.config.targets)
        self.window_len = self.config.context_length
        self.sql_file = self.data_path / 'carbonsense_v2.sql'
        self.sites = sites

        if sites is None:
            with sqlite3.connect(self.sql_file) as conn:
                result = conn.execute("SELECT DISTINCT site FROM ec_data;").fetchall()
                self.sites = [s[0] for s in result]

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.target_abs_limit = 100

        indexes = []
        print('Indexing sites...')
        target_boolean = ' OR '.join([f'{t} IS NOT NULL' for t in self.config.targets])
        with sqlite3.connect(self.sql_file) as conn:
            for site in tqdm(self.sites):
                ids = conn.execute(
                    f'SELECT id FROM ec_data WHERE site == "{site}" AND ({target_boolean}) ORDER BY id;'
                ).fetchall()
                ids = [i[0] for i in ids]
                ids = ids[self.config.context_length - 1:]
                indexes.extend(ids)
        self.data = np.array(indexes, dtype=np.int32)

    def __len__(self):
        return len(self.data)

    def _load_image(self, filename):
        with Image.open(self.data_path / 'phenocam' / filename) as img_r:
            img = (np.array(img_r.convert('RGB')) / 255).astype(np.float32)
            return self.transform(img)

    def __getitem__(self, idx):
        top_index = int(self.data[idx])
        bottom_index = top_index - self.config.context_length + 1

        with sqlite3.connect(self.sql_file) as conn:
            ec_data = conn.execute(
                f'SELECT {",".join(self.columns)} FROM ec_data '
                f'WHERE id >= {bottom_index} AND id <= {top_index} ORDER BY id;'
            ).fetchall()

            modis_result = []
            phenocam_result = []
            if self.config.use_modis:
                modis_result = conn.execute(
                    f'SELECT row_id, data FROM modis_data WHERE row_id >= {bottom_index} AND row_id <= {top_index};'
                ).fetchall()
            if self.config.use_phenocam:
                phenocam_result = conn.execute(
                    f'SELECT row_id, files FROM phenocam_data WHERE row_id >= {bottom_index} AND row_id <= {top_index};'
                ).fetchall()

            df = pd.DataFrame(data=ec_data, columns=self.columns)
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            for targ in self.config.targets:
                targ_numeric = pd.to_numeric(df[targ], errors='coerce')
                df.loc[targ_numeric.abs() > self.target_abs_limit, targ] = np.nan

            assert len(df['site'].unique()) == 1, \
                f'Pulled rows from multiple sites\nTop: {top_index}, Bottom: {bottom_index}'
            site = df['site'].unique()[0]

            aux_result = conn.execute(
                f'SELECT {",".join(self.config.aux_data)} FROM site_data WHERE site == "{site}";'
            ).fetchall()
            aux_data = {self.config.aux_data[i]: aux_result[0][i] for i in range(len(self.config.aux_data))}
            igbp = aux_data['igbp']

        ec_timestamps = df['timestamp'].tolist()
        ec_data = torch.tensor(
            df[list(self.config.predictors)].fillna(value=np.nan).astype(np.float32).values
        )
        target_fluxes = torch.tensor(
            df[list(self.config.targets)].fillna(value=np.nan).astype(np.float32).values
        )

        modis_data = []
        if self.config.use_modis:
            modis_from_bytes = lambda x: torch.tensor(np.frombuffer(x, dtype=np.float32).reshape(9, 8, 8))
            for _, bytestring in modis_result:
                modis_data.append(modis_from_bytes(bytestring))

        phenocam_ir = []
        phenocam_rgb = []
        if self.config.use_phenocam:
            for _, filetext in phenocam_result:
                files = filetext.split(',')
                phenocam_ir.extend([self._load_image(f) for f in files if '_IR_' in f])
                phenocam_rgb.extend([self._load_image(f) for f in files if '_IR_' not in f])

        if self.config.single_image:
            modis_data = modis_data[:1]
            phenocam_ir = phenocam_ir[:1]
            phenocam_rgb = phenocam_rgb[:1]

        aux_tensor = torch.tensor([
            aux_data['lat'] / 180.0 if aux_data.get('lat') is not None else np.nan,
            aux_data['lon'] / 180.0 if aux_data.get('lon') is not None else np.nan,
            aux_data['elev'] / 8000.0 if aux_data.get('elev') is not None else np.nan,
        ]).to(torch.float32)

        return (site, igbp, ec_timestamps,
                self.config.predictors, ec_data,
                ('lat', 'lon', 'elev'), aux_tensor,
                tuple(modis_data), tuple(phenocam_ir), tuple(phenocam_rgb),
                self.config.targets, target_fluxes)

    def collate_fn(self, batch):
        sites, igbp, ts, preds, pred_data, aux, aux_data, modis, ph_ir, ph_rgb, targs, targ_data = zip(*batch)
        preds = preds[0]
        targs = targs[0]
        aux = aux[0]
        pred_data = torch.stack(pred_data, dim=0)
        targ_data = torch.stack(targ_data, dim=0)
        aux_data = torch.stack(aux_data, dim=0)
        return EcoPerceiverBatch(
            sites, igbp, ts, preds, pred_data,
            aux, aux_data,
            modis, ph_ir, ph_rgb,
            targs, targ_data
        )
