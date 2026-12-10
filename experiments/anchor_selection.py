"""Part (b) experiments: compare anchor-selection methods (report Sec. 3.6, Table 4).

Stages (see the "Evaluation protocol" paragraph of the report):
  geometry  no training: covering radius, mean coverage, curvature density ratio,
            tangent-plane proxy error. Fast.
  train     train the full MoE-SDF with each anchor set (sigma_j initialized from
            the nearest-anchor spacing) and record the held-out SDF error.
  sigma     ablation: nearest-anchor sigma init vs. a constant, for chosen methods.

Results are appended to CSV files in --out; finished rows are skipped, so an
interrupted run can simply be restarted. `--stage summary` prints the tables.

Examples:
    python -m experiments.anchor_selection --stage geometry
    python -m experiments.anchor_selection --stage train --steps 2000
    python -m experiments.anchor_selection --stage sigma --methods curvature_fps
    python -m experiments.anchor_selection --stage summary
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from moe_sdf.anchor_metrics import coverage, curvature_density_ratio, proxy_error
from moe_sdf.anchors import ANCHOR_METHODS, estimate_curvature, nearest_anchor_sigma, select_anchors
from moe_sdf.config import LossConfig, ModelConfig
from moe_sdf.data import load_shape

METHOD_ORDER = ["uniform", "fps", "curvature_weighted", "kmeans", "curvature_fps"]
METHOD_LABEL = {
    "uniform": "Uniform random",
    "fps": "FPS",
    "curvature_weighted": "Curvature-weighted",
    "kmeans": "$K$-means centers",
    "curvature_fps": "Curvature-adaptive FPS",
}
CONSTANT_SIGMA = 0.1  # ModelConfig default, used as the "constant" arm of the sigma ablation


# ----------------------------------------------------------------- CSV helpers
def _read(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def _append(path, row):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def _done(rows, **key):
    return any(all(str(r.get(k)) == str(v) for k, v in key.items()) for r in rows)


# ---------------------------------------------------------------------- shapes
class ShapeCache:
    """Loads each shape once (training pool + held-out pool + curvature)."""

    def __init__(self, n_surface):
        self.n_surface = n_surface
        self._cache = {}

    def get(self, spec):
        if spec not in self._cache:
            t0 = time.time()
            shape = load_shape(spec, seed=0, n_surface=self.n_surface)
            held_out = load_shape(spec, seed=10_000, n_surface=10_000)
            curv = estimate_curvature(shape.surface_points, shape.surface_normals)
            print(f"[{spec}] loaded in {time.time() - t0:.1f}s ({len(shape.surface_points)} surface samples)", flush=True)
            self._cache[spec] = (shape, held_out, curv)
        return self._cache[spec]


def _anchors(shape, curv, method, K, seed, args):
    t0 = time.time()
    p, n, idx = select_anchors(shape.surface_points, shape.surface_normals, K, method=method, seed=seed,
                               return_indices=True, curvature=curv, mu=args.mu, fit_points=args.kmeans_fit_points)
    return p, n, idx, time.time() - t0


# ---------------------------------------------------------------------- stages
def stage_geometry(args, shapes):
    out = Path(args.out) / "geometry.csv"
    rows = _read(out)
    for spec in args.shapes:
        for K in args.K:
            for method in args.methods:
                for seed in args.seeds:
                    if _done(rows, shape=spec, K=K, method=method, seed=seed):
                        continue
                    shape, held_out, curv = shapes.get(spec)
                    p, n, idx, secs = _anchors(shape, curv, method, K, seed, args)
                    row = {"shape": spec, "K": K, "method": method, "seed": seed, "select_seconds": round(secs, 3),
                           **coverage(shape.surface_points, p),
                           "curv_density_ratio": curvature_density_ratio(shape.surface_points, curv, p),
                           **proxy_error(held_out, p, n, nearest_anchor_sigma(p))}
                    _append(out, row)
                    rows.append(row)
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def _train_one(args, shape, held_out, p, n, sigma, seed):
    from moe_sdf.train import evaluate, train

    model_cfg = ModelConfig(modulation="gaussian_per_expert")
    t0 = time.time()
    model, history = train(shape, model_cfg, LossConfig(), steps=args.steps, seed=seed, device=args.device,
                           batch_volume=args.batch_volume, batch_surface=args.batch_volume // 4,
                           anchors=(p, n), sigma_init=sigma, verbose=False)
    dev = next(model.parameters()).device
    m = evaluate(model, held_out, dev)
    return {"train_mae_all": m["mae_all"], "train_mae_near": m["mae_near"], "final_loss": history[-1]["total"],
            "train_seconds": round(time.time() - t0, 1)}


def stage_train(args, shapes):
    out = Path(args.out) / "train.csv"
    rows = _read(out)
    for spec in args.shapes:
        for K in args.K:
            for method in args.methods:
                for seed in args.seeds:
                    if _done(rows, shape=spec, K=K, method=method, seed=seed, steps=args.steps, mu=args.mu):
                        continue
                    shape, held_out, curv = shapes.get(spec)
                    p, n, _, _ = _anchors(shape, curv, method, K, seed, args)
                    row = {"shape": spec, "K": K, "method": method, "seed": seed, "steps": args.steps, "mu": args.mu,
                           **_train_one(args, shape, held_out, p, n, nearest_anchor_sigma(p), seed)}
                    _append(out, row)
                    rows.append(row)
                    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def stage_sigma(args, shapes):
    out = Path(args.out) / "sigma_ablation.csv"
    rows = _read(out)
    for spec in args.shapes:
        for K in args.K:
            for method in args.methods:
                for seed in args.seeds:
                    for init in args.inits:
                        if _done(rows, shape=spec, K=K, method=method, seed=seed, steps=args.steps, sigma_init=init):
                            continue
                        shape, held_out, curv = shapes.get(spec)
                        p, n, _, _ = _anchors(shape, curv, method, K, seed, args)
                        sigma = nearest_anchor_sigma(p) if init == "nearest_anchor" else np.full(K, CONSTANT_SIGMA, np.float32)
                        row = {"shape": spec, "K": K, "method": method, "seed": seed, "steps": args.steps, "sigma_init": init,
                               **_train_one(args, shape, held_out, p, n, sigma, seed)}
                        _append(out, row)
                        rows.append(row)
                        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


# --------------------------------------------------------------------- summary
def _table(rows, metric, Ks, methods, scale=1.0):
    """{method: {K: (mean, std)}} averaged over shapes and seeds."""
    res = {}
    for m in methods:
        res[m] = {}
        for K in Ks:
            vals = [float(r[metric]) * scale for r in rows if r["method"] == m and int(r["K"]) == K and r.get(metric)]
            if vals:
                res[m][K] = (float(np.mean(vals)), float(np.std(vals)))
    return res


def _print_table(title, tab, Ks, methods, fmt="{:.4f}"):
    print(f"\n{title}")
    print(f"{'method':24s}" + "".join(f"{'K=' + str(K):>20s}" for K in Ks))
    for m in methods:
        cells = [f"{fmt.format(tab[m][K][0])} ± {fmt.format(tab[m][K][1])}" if K in tab[m] else "--" for K in Ks]
        print(f"{m:24s}" + "".join(f"{c:>20s}" for c in cells))


def stage_summary(args):
    out = Path(args.out)
    geo, trn, sig = _read(out / "geometry.csv"), _read(out / "train.csv"), _read(out / "sigma_ablation.csv")
    methods = [m for m in METHOD_ORDER if m in args.methods]
    Ks = sorted(args.K)
    print(f"Averaged over shapes {sorted({r['shape'] for r in geo + trn})} and seeds; mean ± std.")
    if geo:
        for metric, title in [("cover_max", "Covering radius Delta_K (lower is better)"),
                              ("cover_mean", "Mean coverage distance (lower is better)"),
                              ("curv_density_ratio", "Coverage distance, top-20% curvature / rest (1 = even, < 1 = denser where curved)"),
                              ("proxy_mae_near", "Tangent-plane proxy error near the surface (lower is better)")]:
            _print_table(title, _table(geo, metric, Ks, methods), Ks, methods)
    if trn:
        _print_table("Trained model: SDF error near the surface (lower is better)", _table(trn, "train_mae_near", Ks, methods), Ks, methods, "{:.5f}")
    if sig:
        print("\nSigma-initialization ablation (SDF error near the surface)")
        for init in ("nearest_anchor", "constant"):
            sub = [r for r in sig if r["sigma_init"] == init]
            _print_table(f"  sigma init = {init}", _table(sub, "train_mae_near", Ks, methods), Ks, methods, "{:.5f}")

    # LaTeX rows for Table 4 of the report (Delta_K | trained SDF error near surface)
    if geo:
        cov = _table(geo, "cover_max", Ks, methods)
        err = _table(trn, "train_mae_near", Ks, methods) if trn else {m: {} for m in methods}
        print("\n% LaTeX rows for Table~\\ref{tab:anchor-results}")
        for m in methods:
            c = [f"{cov[m][K][0]:.3f}" if K in cov[m] else "--" for K in Ks]
            e = [f"{err[m][K][0] * 1e3:.2f}" if K in err.get(m, {}) else "--" for K in Ks]
            print(f"{METHOD_LABEL[m]} & " + " & ".join(c + e) + r"\\")
        if trn:
            print("% (SDF errors are x 10^-3)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["geometry", "train", "sigma", "summary"], default="geometry")
    ap.add_argument("--shapes", nargs="+", default=["torus", "box", "cylinder"], help="'sphere', 'torus', 'box', 'cylinder' or mesh paths")
    ap.add_argument("--methods", nargs="+", default=METHOD_ORDER, choices=sorted(ANCHOR_METHODS))
    ap.add_argument("--K", nargs="+", type=int, default=[64, 256, 1024])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--mu", type=float, default=0.25, help="uniform floor in the curvature probabilities")
    ap.add_argument("--kmeans-fit-points", type=int, default=20_000, help="fit K-means on this many samples")
    ap.add_argument("--n-surface", type=int, default=100_000, help="surface samples L per shape")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-volume", type=int, default=2048)
    ap.add_argument("--inits", nargs="+", default=["nearest_anchor", "constant"], choices=["nearest_anchor", "constant"],
                    help="sigma stage: which initializations to train (nearest_anchor runs already exist in train.csv)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/anchor_selection")
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    if args.stage == "summary":
        stage_summary(args)
        return
    shapes = ShapeCache(args.n_surface)
    {"geometry": stage_geometry, "train": stage_train, "sigma": stage_sigma}[args.stage](args, shapes)
    stage_summary(args)


if __name__ == "__main__":
    main()
