"""Interactive entry points for the paper's footprint solver and controls."""
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.ndimage import map_coordinates

from study.atprk import AreaKriging
from study.footprint_solver import constrained_fit, fit_shift_models, interpolation, model, surface
from study.reconstruction import BLOCK, CORE, COUNT, QUERY, SHIFTS, SIZE, STEP, block_mean, contrasts, normalized_ranks

STUDY = Path(__file__).resolve().parent / "study"
W = interpolation(SIZE)
WB = W[CORE].reshape(COUNT, QUERY, W.shape[1]).mean(1)

ranks = normalized_ranks


def query_stats(grid, pair):
    bins = block_mean(grid[CORE, CORE], QUERY)
    high, low = (float(bins[tuple(point)]) for point in pair)
    return {"high": high, "low": low, "contrast": high - low}


class MetricFit:
    def __init__(self, score, coarse):
        self.coarse = np.asarray(coarse, dtype=float)
        self.rank = ranks(score)
        self.ramps = np.clip(4 * self.rank.astype(float)[..., None] - np.arange(4), 0, 1)
        self.ramp_bins = block_mean(self.ramps[CORE, CORE], QUERY)
        self.shifts = SHIFTS
        self.models = [model(W, self.coarse, self.ramps, shift) for shift in self.shifts]
        self.fits, self.best, _, self.linear = fit_shift_models(self.models)
        self.base = self.make(self.best)
        self.pairs = [(a, b) for _, a, b in contrasts(self.ramps, self.rank)]

    @staticmethod
    def rms(values):
        return float(np.sqrt(np.mean(values**2)))

    def make(self, fit):
        _, index, gains = fit
        return surface(W, self.models[index][0], self.ramps, gains)

    def residual(self, grid, shift):
        y, x = shift
        inner = SIZE - BLOCK
        return float(np.abs(block_mean(grid[BLOCK+y:inner+y, BLOCK+x:inner+x]) - self.coarse).max())

    def summarize(self, grid, fit, pair):
        cost, index, gains = fit
        shift = self.shifts[index]
        return {**query_stats(grid, pair), "roughness": cost, "shift": list(shift),
                "gains": gains.tolist(), "residual": self.residual(grid, shift)}

    def audit(self, pair, cap):
        a, b = pair
        reg = self.ramp_bins[tuple(a)] - self.ramp_bins[tuple(b)]
        candidates = []
        for index, (knots, curvature) in enumerate(self.models):
            q = WB[a[0]] @ knots.transpose(2, 0, 1) @ WB[a[1]]
            q -= WB[b[0]] @ knots.transpose(2, 0, 1) @ WB[b[1]]
            q[1:] += reg
            fit = constrained_fit(curvature, q, cap=cap)
            if fit is not None:
                candidates.append((fit[0], index, fit[1]))
        base = self.summarize(self.base, self.best, pair)
        if not candidates:
            return None, {"base": base, "alternative": None, "margin": None, "status": "infeasible"}
        selected = min(candidates, key=lambda fit: fit[0])
        witness = self.make(selected)
        alt = self.summarize(witness, selected, pair)
        return witness, {"base": base, "alternative": alt,
                         "margin": max(0., alt["roughness"] - base["roughness"]), "status": "feasible"}

    def controls(self):
        coordinates = (np.arange(SIZE) - (BLOCK + BLOCK / 2 - 0.5)) / BLOCK
        coords = np.meshgrid(coordinates, coordinates, indexing="ij")
        target = self.models[0][1][:, 0]
        terrain = self.make((self.rms(target), 0, np.zeros(4)))
        nominal = self.make(self.fits[0]) if self.best[1] != 0 else self.base
        atprk, stats = kriging().predict(self.rank, self.coarse)
        # The paper's ATPRK prediction is defined over the inner observation support.
        atprk = np.pad(atprk, BLOCK, constant_values=np.nan)
        return {"Bilinear": map_coordinates(self.coarse, coords, order=1, mode="nearest"),
                "Terrain only": terrain, "One gain": self.make(self.linear),
                "Four gains · nominal": nominal, "ATPRK": atprk}, stats


_kriging = None
_kriging_lock = Lock()


def kriging():
    global _kriging
    with _kriging_lock:
        if _kriging is None:
            _kriging = AreaKriging()
        return _kriging
