"""Single-image dense DSM pilot with a finite global alignment set and contrast counterexamples."""
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import linprog, lsq_linear
from scipy.stats import rankdata

SIZE = 512
BLOCK = 32
QUERY = 16
CORE = slice(BLOCK, SIZE - BLOCK)
COUNT = (SIZE - 2 * BLOCK) // QUERY
COARSE_SIDE = (SIZE - 2 * BLOCK) // BLOCK
SHIFTS = [(0, 0), (-4, 0), (4, 0), (0, -4), (0, 4)]
STEP = 2.0
SLACK = 0.5


def normalized_ranks(score):
    array = np.asarray(score)
    return ((rankdata(array).reshape(array.shape) - 1) / (array.size - 1)).astype("float32")


def block_mean(array, n=BLOCK):
    h, w = array.shape[:2]
    return array.reshape(h//n, n, w//n, n, *array.shape[2:]).mean(axis=(1, 3))

def design_image(score):
    h, w = score.shape
    def hats(size):
        t = 2 * np.linspace(0, 1, size)[:, None]
        return np.maximum(1 - abs(t - np.arange(3)), 0)
    terrain = np.einsum("ya,xb->yxab", hats(h), hats(w)).reshape(h, w, 9)
    ranks = normalized_ranks(score).astype(float)
    ramps = np.clip(4*ranks[:, :, None] - np.arange(4), 0, 1)
    return np.concatenate((terrain, ramps), axis=2), ranks

def operator(basis, shift):
    y, x = shift
    h, w = basis.shape[:2]
    crop = basis[BLOCK+y:h-BLOCK+y, BLOCK+x:w-BLOCK+x]
    return block_mean(crop).reshape(-1, basis.shape[-1])

def fit_max_error(X, y, contrast=None):
    # Last variable is the maximum absolute footprint residual, in metres.
    rows = np.vstack((X, -X))
    lhs = np.column_stack((rows, -np.ones(len(rows))))
    rhs = np.r_[y, -y]
    if contrast is not None:
        lhs = np.vstack((lhs, np.r_[contrast, 0]))
        rhs = np.r_[rhs, STEP]
    bounds = [(None, None)]*9 + [(0, None)]*4 + [(0, None)]
    result = linprog(np.r_[np.zeros(13), 1], A_ub=lhs, b_ub=rhs, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[-1], result.x[:-1]

def contrasts(basis, ranks):
    # One image-only query per quadrant. Each pair consists of adjacent 3.2 m squares.
    n = 16
    bands = block_mean(basis[BLOCK:-BLOCK,BLOCK:-BLOCK], n)
    rank = block_mean(ranks[BLOCK:-BLOCK,BLOCK:-BLOCK], n)
    half = rank.shape[0]//2
    for row, col in [(0,0),(0,half),(half,0),(half,half)]:
        candidates = []
        for i in range(row,row+half):
            for j in range(col,col+half):
                for di,dj in [(0,1),(1,0)]:
                    k,l=i+di,j+dj
                    if k<row+half and l<col+half:
                        candidates.append((abs(rank[i,j]-rank[k,l]),(i,j),(k,l)))
        _, a, b = max(candidates)
        if rank[a]<rank[b]: a,b=b,a
        yield bands[a]-bands[b], a,b

def analyze(path, scorefile, split, example):
    with np.load(path) as data:
        truth=data["z"].astype(float)
        rgb=data["rgb"]
    basis,ranks=design_image(np.load(scorefile))
    coarse=block_mean(truth)
    anchor=coarse[1:-1,1:-1].ravel()
    origin=anchor.mean()
    target=anchor-origin
    operators=[operator(basis,d) for d in SHIFTS]
    fits=[fit_max_error(X,target) for X in operators]
    eps0=min(row[0] for row in fits)
    solutions=[lsq_linear(X,target,bounds=(np.r_[np.full(9,-np.inf),np.zeros(4)],np.inf)) for X in operators]
    shift_idx=int(np.argmin([v.cost for v in solutions]))
    pred=basis@solutions[shift_idx].x+origin
    yy,xx=np.indices(truth.shape)
    # The baselines receive the same interior footprints used by the proposed method.
    bilinear=map_coordinates(coarse[1:-1,1:-1],[(yy+.5)/BLOCK-1.5,(xx+.5)/BLOCK-1.5],order=1,mode="nearest")
    X=operators[0]
    # A nonnegative affine rank calibration and the same nine terrain coefficients.
    affine_basis=np.concatenate((basis[:,:,:9],ranks[:,:,None]),axis=2)
    affine_X=operator(affine_basis,(0,0))
    theta=lsq_linear(affine_X,target,bounds=(np.r_[np.full(9,-np.inf),0],np.inf)).x
    affine=affine_basis@theta+origin
    core=np.s_[BLOCK:-BLOCK,BLOCK:-BLOCK]
    def mae(z): return float(np.abs(z[core]-truth[core]).mean())
    record=dict(tile=path.stem,split=split,mae=mae(pred),bilinear_mae=mae(bilinear),affine_mae=mae(affine),
                residual_floor_m=eps0,shift_row=SHIFTS[shift_idx][0],shift_col=SHIFTS[shift_idx][1])
    validity=block_mean(truth[core],16)
    features=[]
    for q,a,b in contrasts(basis,ranks):
        erasures=[fit_max_error(op,target,q) for op in operators]
        j=int(np.argmin([v[0] for v in erasures]))
        floor,witness=erasures[j]
        assert q@witness<=STEP+1e-6 and np.max(np.abs(operators[j]@witness-target))<=floor+1e-6
        gap=max(0.,floor-eps0)
        features.append(dict(tile=path.stem,split=split,high_row=a[0],high_col=a[1],low_row=b[0],low_col=b[1],
                             reference_m=validity[a]-validity[b],prediction_m=q@solutions[shift_idx].x,
                             residual_floor_m=eps0,erasure_floor_m=floor,margin_m=gap,
                             nominal_margin_m=max(0.,erasures[0][0]-fits[0][0]),
                             required_at_budget=gap>SLACK+1e-7))
        if example is not None and len(features)==1:
            np.savez_compressed(example,rgb=rgb,relative_rank=ranks.astype('f4'),dsm=pred.astype('f4'),
                                alternative_dsm=(basis@witness+origin).astype('f4'),coarse_interior=coarse[1:-1,1:-1],
                                reference=truth.astype('f4'),witness_shift_px=SHIFTS[j],high_block=a,low_block=b)
    return record,features

def main():
    import pandas as pd

    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    records,features=[],[]
    for path in sorted((args.archive/"tiles").glob("*.npz")):
        name=path.stem+".npy"
        score=args.archive/"priors"/name
        split="previous 18" if score.exists() else "additional tiles"
        if not score.exists(): score=args.cache/name
        if not score.exists(): raise FileNotFoundError(score)
        ex=args.output/"example.npz" if not records else None
        r,f=analyze(path,score,split,ex)
        records.append(r)
        features.extend(f)
    pd.DataFrame(records).to_csv(args.output/"tiles.csv",index=False)
    pd.DataFrame(features).to_csv(args.output/"contrasts.csv",index=False)
    print(pd.DataFrame(records).groupby("split")[["mae","bilinear_mae","affine_mae","residual_floor_m"]].mean())
    print(pd.crosstab(pd.DataFrame(features).required_at_budget,pd.DataFrame(features).reference_m>STEP))
if __name__=="__main__":
    main()
