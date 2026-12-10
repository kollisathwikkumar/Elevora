"""Global area-to-point regression kriging on the same fine-rank and coarse-DSM grids."""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import nnls
from scipy.signal import fftconvolve

try:
    from .reconstruction import BLOCK, COARSE_SIDE as SIDE, SIZE, block_mean, normalized_ranks
except ImportError:
    from reconstruction import BLOCK, COARSE_SIDE as SIDE, SIZE, block_mean, normalized_ranks

RANGES = np.geomspace(0.25, 12, 25)  # exponential length, in coarse-cell widths


class AreaKriging:
    def __init__(self):
        coords = np.indices((SIDE, SIDE)).reshape(2, -1).T
        self.lags = np.abs(coords[:, None] - coords[None, :])
        self.i, self.j = np.triu_indices(len(coords), k=1)
        squared = (self.lags[self.i, self.j] ** 2).sum(axis=1)
        keep = squared <= 7**2
        self.i, self.j = self.i[keep], self.j[keep]
        _, self.bin_id, self.count = np.unique(squared[keep], return_inverse=True, return_counts=True)
        offsets = np.arange(1 - BLOCK, BLOCK)
        weights = (BLOCK - abs(offsets)) / BLOCK**2
        self.block_cov = []
        for length in RANGES:
            lookup = np.empty((SIDE, SIDE))
            for dy in range(SIDE):
                y = dy + offsets[:, None] / BLOCK
                for dx in range(dy + 1):
                    distance = np.hypot(y, dx + offsets[None, :] / BLOCK)
                    lookup[dy,dx] = lookup[dx,dy] = weights @ np.exp(-distance / length) @ weights
            self.block_cov.append(lookup)

    def bin_average(self, values):
        return np.bincount(self.bin_id, weights=values) / self.count

    def predict(self, raw_score, y):
        rank = normalized_ranks(raw_score)[BLOCK:-BLOCK, BLOCK:-BLOCK]
        coarse_rank = block_mean(rank).ravel()
        regressors = np.column_stack((np.ones(coarse_rank.size), coarse_rank))
        intercept, slope = np.linalg.lstsq(regressors, y.ravel(), rcond=None)[0]
        trend = intercept + slope * rank
        residual = (y - block_mean(trend)).ravel()
        if np.ptp(residual) < 1e-10:
            return trend + residual.mean(), dict(length_cells=0, sill=0, coarse_nugget=0)

        # Deconvolution by forward regularization of the fine covariance. Estimate
        # range, sill and nugget using only pair-count-weighted coarse residual lags.
        empirical = self.bin_average(.5*(residual[self.i]-residual[self.j])**2)
        weights = np.sqrt(self.count)
        candidates = []
        dy, dx = self.lags[self.i,self.j].T
        for length, lookup in zip(RANGES, self.block_cov):
            gamma = self.bin_average(lookup[0,0]-lookup[dy,dx])
            design = np.column_stack((gamma, np.ones_like(gamma)))
            (sill, nugget), loss = nnls(weights[:,None]*design, weights*empirical)
            candidates.append((loss, length, sill, nugget, lookup))
        _, length, sill, nugget, lookup = min(candidates, key=lambda v:v[0])
        base_cov = sill * lookup[self.lags[:,:,0],self.lags[:,:,1]]
        factor = None
        used_nugget = nugget
        for jitter in (0., 1e-8, 1e-6, 1e-4, 1e-2):
            used_nugget = float(nugget) + jitter * max(float(sill), 1.0)
            if used_nugget <= 0 and sill <= 0:
                continue
            cov = base_cov.copy()
            cov.flat[::len(cov)+1] += used_nugget
            try:
                factor = cho_factor(cov)
                break
            except np.linalg.LinAlgError:
                continue
        if factor is None:
            raise ValueError("ATPRK covariance matrix could not be factored for this DSM.")
        ones = np.ones_like(residual)
        denom = float(ones @ cho_solve(factor, ones))
        if abs(denom) < 1e-20:
            raise ValueError("ATPRK covariance system is degenerate for this DSM.")
        mean = float(ones @ cho_solve(factor, residual)) / denom
        alpha = cho_solve(factor, residual-mean)
        expanded = np.repeat(np.repeat(alpha.reshape(SIDE,SIDE), BLOCK, axis=0), BLOCK, axis=1)
        delta = np.arange(1 - len(rank), len(rank)) / BLOCK
        kernel = np.exp(-np.hypot(delta[:,None],delta[None,:])/length)
        fine_residual = mean + used_nugget*expanded + (sill/BLOCK**2)*fftconvolve(expanded,kernel,mode='same')
        pred = trend + fine_residual
        if not np.isfinite(pred).all() or np.max(np.abs(block_mean(pred)-y)) >= 1e-5:
            raise ValueError("ATPRK could not preserve coarse footprint means within tolerance.")
        return pred, dict(length_cells=length, sill=sill, coarse_nugget=used_nugget)


def french(estimator, archive, cache, root):
    import pandas as pd

    rows = []
    for tile in sorted((archive/'tiles').glob('*.npz')):
        prior = archive/'priors'/(tile.stem+'.npy')
        split = 'previous 18' if prior.exists() else 'additional tiles'
        if not prior.exists():
            prior = cache/prior.name
        with np.load(tile) as data:
            truth = data['z'].astype(float)
        y = block_mean(truth)[1:-1,1:-1]
        pred, fit = estimator.predict(np.load(prior), y)
        rows.append(dict(tile=tile.stem,split=split,mae=np.abs(pred-truth[BLOCK:-BLOCK,BLOCK:-BLOCK]).mean(),
                         max_footprint_error=np.abs(block_mean(pred)-y).max(),**fit))
    pd.DataFrame(rows).to_csv(root/'results/atprk_tiles.csv',index=False)


def dutch(estimator, cache, checkpoint, root):
    import pandas as pd
    import torch
    from PIL import Image
    from transformers import AutoModelForDepthEstimation, AutoImageProcessor
    import sys
    sys.path.insert(0,str(root/'Netherlands holdout'))
    from experiment import area_matrix
    processor = AutoImageProcessor.from_pretrained(str(checkpoint),use_fast=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForDepthEstimation.from_pretrained(str(checkpoint)).to(device).eval()
    area = area_matrix()
    out = root/'Netherlands holdout'
    windows = pd.read_csv(out/'windows.csv').query("status=='included'")
    rows = []
    for w in windows.itertuples():
        folder = cache/w.sheet
        y = np.load(folder/(w.tile+'_coarse.npy'))[1:-1,1:-1].astype(float)
        with torch.inference_mode(), Image.open(folder/(w.tile+'_rgb.png')) as rgb:
            inputs = processor(images=rgb.convert('RGB'),return_tensors='pt').to(device)
            raw = model(**inputs).predicted_depth[:,None]
            score = torch.nn.functional.interpolate(raw,size=(SIZE,SIZE),mode='bicubic',align_corners=False).squeeze().cpu().numpy()
        pred, fit = estimator.predict(score,y)
        mapped = area @ pred @ area.T
        ref = np.load(folder/(w.tile+'_ref.npy'))[10:-10,10:-10]
        rows.append(dict(tile=w.tile,sheet=w.sheet,mae=np.nanmean(np.abs(mapped-ref)),
                         max_footprint_error=np.abs(block_mean(pred)-y).max(),**fit))
    pd.DataFrame(rows).to_csv(out/'atprk_tiles.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ['archive','prior_cache','dutch_cache','checkpoint']:
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    estimator = AreaKriging()
    french(estimator,args.archive,args.prior_cache,root)
    dutch(estimator,args.dutch_cache,args.checkpoint,root)
