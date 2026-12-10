"""Exact box-mean reconstruction and terrain-curvature cost of removing a visible step."""
from pathlib import Path
import argparse
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import lsq_linear
try:
    from .reconstruction import SHIFTS, BLOCK, STEP, block_mean, contrasts, normalized_ranks
except ImportError:
    from reconstruction import SHIFTS, BLOCK, STEP, block_mean, contrasts, normalized_ranks

def interpolation(size):
    # Extrapolate the boundary using the closest knot. Centres are those of interior blocks.
    knots=np.arange(1,size//BLOCK-1)*BLOCK+(BLOCK-1)/2
    t=np.clip((np.arange(size)-knots[0])/BLOCK,0,len(knots)-1)
    return np.maximum(1-np.abs(t[:,None]-np.arange(len(knots))),0)

def box_axis(W,d):
    return W[BLOCK+d:len(W)-BLOCK+d].reshape(-1,BLOCK,W.shape[1]).mean(1)

def rough(C):
    # Metres of second difference, with the mixed term weighted twice in the squared norm.
    return np.concatenate((np.diff(C,n=2,axis=0).reshape(-1,C.shape[-1]),
                           np.diff(C,n=2,axis=1).reshape(-1,C.shape[-1]),
                           (np.sqrt(2)*np.diff(np.diff(C,axis=0),axis=1)).reshape(-1,C.shape[-1])))

def model(W, y, R, shift):
    dy,dx=shift
    h,w=R.shape[:2]
    AR=block_mean(R[BLOCK+dy:h-BLOCK+dy,BLOCK+dx:w-BLOCK+dx])
    Ay,Ax=box_axis(W,dy),box_axis(W,dx)
    values=np.concatenate((y[:,:,None],-AR),axis=2)
    C=np.stack([np.linalg.solve(Ax,np.linalg.solve(Ay,values[:,:,k]).T).T for k in range(5)],axis=2)
    K=rough(C)
    # Verify the eliminated terrain coefficients give an exact right inverse and null modes.
    check=np.stack([Ay@C[:,:,k]@Ax.T for k in range(5)],axis=2)
    if not np.isfinite(C).all() or np.max(np.abs(check-values))>=1e-8:
        raise ValueError("Footprint model could not invert the coarse box-mean operator.")
    return C,K

def constrained_fit(K, q, cap=STEP):
    # For each face of the positive orthant, solve ordinary least squares with or
    # without the active contrast equality. All global minimizers lie on one such face.
    best = None
    for bits in range(16):
        ids = [j for j in range(4) if bits & (1 << j)]
        A = K[:, 1:][:, ids]
        v = q[1:][ids]
        for active in (False, True):
            if active:
                norm = float(v @ v)
                if norm < 1e-22:
                    continue
                u = v * ((cap - q[0]) / norm)
                Z = null_space(v[None, :])
                if Z.shape[1]:
                    u = u + Z @ np.linalg.lstsq(A @ Z, -K[:, 0] - A @ u, rcond=None)[0]
            else:
                u = np.linalg.lstsq(A, -K[:, 0], rcond=None)[0] if ids else np.zeros(0)
            t = np.zeros(4)
            t[ids] = u
            if np.min(t) < -1e-8 or q[0] + q[1:] @ t > cap + 1e-8:
                continue
            cost = float(np.sqrt(np.mean((K[:, 0] + K[:, 1:] @ t)**2)))
            if best is None or cost < best[0]:
                best = (cost, t)
    return best


def fit_shift_models(models):
    """Fit constrained four-gain and single-gain baselines across alignment shifts."""
    fits, linear_fits = [], []
    for index, (_, curvature) in enumerate(models):
        target = -curvature[:, 0]
        design = curvature[:, 1:]
        gains = lsq_linear(design, target, bounds=(0, np.inf)).x
        rms = float(np.sqrt(np.mean((design @ gains - target)**2)))
        fits.append((rms, index, gains))
        direction = design.sum(axis=1)
        gain = max(0., float(direction @ target) / max(float(direction @ direction), 1e-20))
        linear_rms = float(np.sqrt(np.mean((gain * direction - target)**2)))
        linear_fits.append((linear_rms, index, np.full(4, gain)))
    return fits, min(fits, key=lambda fit: fit[0]), linear_fits, min(linear_fits, key=lambda fit: fit[0])


def surface(W, C, R, t):
    return W @ (C[:, :, 0] + C[:, :, 1:] @ t) @ W.T + R @ t


def run(tile, score, split, example):
    with np.load(tile) as d:
        rgb = d["rgb"]
        truth = d["z"].astype(float)
    rank = normalized_ranks(np.load(score)).astype(float)
    R = np.clip(4 * rank[:, :, None] - np.arange(4), 0, 1)
    W = interpolation(len(rank))
    y = block_mean(truth)[1:-1, 1:-1]
    models = [model(W, y, R, shift) for shift in SHIFTS]
    fits, (base, j, t), _, (_, linear_idx, linear_t) = fit_shift_models(models)
    pred = surface(W, models[j][0], R, t)
    C0 = models[0][0]
    coarse_only = W @ C0[:, :, 0] @ W.T
    # Matched controls use the same footprint operator and curvature objective.
    linear = surface(W, models[linear_idx][0], R, linear_t)
    nominal = surface(W, C0, R, fits[0][2])
    core=np.s_[BLOCK:-BLOCK,BLOCK:-BLOCK]
    wb=W[BLOCK:-BLOCK].reshape(-1,16,W.shape[1]).mean(1)
    actual=block_mean(truth[core],16)
    bits=[]
    for rank_difference,a,b in contrasts(R,rank):
        erasures=[]
        for k,(C,K) in enumerate(models):
            terrain=np.einsum('i,ijc,j->c',wb[a[0]],C,wb[a[1]])-np.einsum('i,ijc,j->c',wb[b[0]],C,wb[b[1]])
            terrain[1:]+=rank_difference
            e=constrained_fit(K,terrain)
            if e is not None: erasures.append((e[0],k,e[1]))
        if not erasures: floor,widx,wit=np.inf,None,None
        else: floor,widx,wit=min(erasures,key=lambda e:e[0])
        margin=max(0,floor-base)
        bits.append(dict(tile=tile.stem,split=split,a_row=a[0],a_col=a[1],b_row=b[0],b_col=b[1],
                         reference_m=actual[a]-actual[b],prediction_m=block_mean(pred[core],16)[a]-block_mean(pred[core],16)[b],
                         roughness_m=base,erased_m=floor,margin_m=margin))
        if example and len(bits)==1 and wit is not None:
            alt=surface(W,models[widx][0],R,wit)
            dy,dx=SHIFTS[widx]
            assert np.max(np.abs(block_mean(alt[BLOCK+dy:len(alt)-BLOCK+dy,BLOCK+dx:len(alt)-BLOCK+dx])-y))<1e-6
            altBlocks=block_mean(alt[core],16)
            assert altBlocks[a]-altBlocks[b]<=STEP+1e-7
            np.savez_compressed(example,rgb=rgb,relative_rank=rank.astype('f4'),dsm=pred.astype('f4'),
                                alternative_dsm=alt.astype('f4'),reference=truth.astype('f4'),coarse_interior=y,
                                witness_shift_px=SHIFTS[widx],high_block=a,low_block=b)
    dy,dx=SHIFTS[j]
    discrepancy=float(abs(block_mean(pred[BLOCK+dy:len(pred)-BLOCK+dy,BLOCK+dx:len(pred)-BLOCK+dx])-y).max())
    assert discrepancy<1e-6
    return dict(tile=tile.stem,split=split,mae=np.abs((pred-truth)[core]).mean(),coarse_only_mae=np.abs((coarse_only-truth)[core]).mean(),
                linear_mae=np.abs((linear-truth)[core]).mean(),nominal_mae=np.abs((nominal-truth)[core]).mean(),
                shift_row=dy,shift_col=dx,anchor_error_m=discrepancy),bits

def main():
    import pandas as pd

    p=argparse.ArgumentParser()
    for k in ["archive","cache","output"]: p.add_argument(k,type=Path)
    args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    rows,features=[],[]
    for path in sorted((args.archive/"tiles").glob("*.npz")):
        score=args.archive/"priors"/(path.stem+".npy")
        split="previous 18" if score.exists() else "additional tiles"
        if not score.exists():score=args.cache/score.name
        result,f=run(path,score,split,None if rows else args.output/"example.npz")
        rows.append(result);features.extend(f)
    pd.DataFrame(rows).to_csv(args.output/"exact_tiles.csv",index=False)
    pd.DataFrame(features).to_csv(args.output/"exact_contrasts.csv",index=False)
    print(pd.DataFrame(rows).groupby("split").mae.mean())
if __name__=="__main__":
    main()
