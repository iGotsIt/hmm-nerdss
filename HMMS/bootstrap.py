"""Parametric bootstrap for the hierarchical-Bayes (EB) HMM.

Model being bootstrapped (see eb-hmm-derivation.md):
    theta^(n) ~ N(m, S)                      per-trace level vector, R^L
    z_1 ~ pi,  z_t | z_{t-1} ~ A[z_{t-1}]     shared dynamics
    y_t | z_t = i ~ N(M_i theta^(n), Sigma_i) shared per-state emission cov

Each replicate:
    1. draws a fresh theta^(n) ~ N(m_hat, S_hat) for every trace,
    2. simulates a state path and emissions with EXACTLY the same lengths as the
       traces the original model was fit to,
    3. refits with expectation_maximization_multi_trace_hb using the same
       initialisation procedure as main_multi_hb (GMM levels on the pooled data
       + the fixed starting transition matrix), unless --init truth.

Replicates run in parallel (one process per replicate) and each one is written
to its own .npz as soon as it finishes, so a killed job can be resumed: rerun
the same command and finished replicates are skipped.

Usage:
    python bootstrap.py --fit full_hb_hmm_fit_results_strip_zeros_False.pkl \
        --n-boot 200 --out bootstrap_full --workers 8
    python bootstrap.py --fit ... --out bootstrap_full --summarize-only
"""

import os

# one BLAS thread per worker, otherwise N workers x N threads oversubscribes
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import contextlib
import io
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob
from pathlib import Path

import numpy as np

from hmm_scratch import (
    build_select_matrices,
    expectation_maximization_multi_trace_hb,
    fit_gmm_levels,
)

## each column is a state; numbers are 1-based level indices for intensity
STATEINDEX = np.array(
    [
        [3, 1, 2, 2, 2, 1],
        [3, 3, 1, 2, 3, 3],
        [3, 3, 3, 2, 1, 3],
    ]
)

## starting transition matrix used by main_multi_hb, so the refit follows the
## same estimator as the original fit
A0_MAIN_MULTI_HB = np.array(
    [
        [0.9394, 0.0001, 0.0108, 0.0495, 0.0001, 0.0001],
        [0.0472, 0.5279, 0.4121, 0.0128, 0, 0],
        [0.0147, 0.0597, 0.5057, 0.1005, 0.3194, 0],
        [0.0001, 0.0555, 0.3652, 0.2535, 0.3252, 0.0005],
        [0.0001, 0, 0.2417, 0.1869, 0.5712, 0.0001],
        [0.0001, 0, 0, 0.0001, 0.0001, 0.9997],
    ]
)


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------
def selection_matrices(stateindex):
    """M_all[i] is (d, L) with u_i = M_all[i] @ theta, same as in the EM."""
    Mg, Mb, Mr = build_select_matrices(stateindex)
    return [
        np.hstack([Mg[:, :, i], Mb[:, :, i], Mr[:, :, i]])
        for i in range(stateindex.shape[1])
    ]


def build_states_from_hmm(rng, pi, A, length):
    """Sample a state path of the given length from (pi, A)."""
    Nstate = len(pi)

    ## wtf lol
    ## oh it's sampling from the discrete simplex of states
    # cumulative rows -> inverse-CDF sampling, much faster than rng.choice per step
    cumA = np.cumsum(A, axis=1)
    cumA[:, -1] = 1.0
    u = rng.random(length)
    z = np.empty(length, dtype=int)
    z[0] = min(np.searchsorted(np.cumsum(pi), u[0], side="right"), Nstate - 1)
    for t in range(1, length):
        z[t] = min(np.searchsorted(cumA[z[t - 1]], u[t], side="right"), Nstate - 1)
    return z


def simulate_trace(rng, z, theta, sigma, M_all):
    """Emissions (d, T) for state path z with this trace's level vector theta."""
    d = M_all[0].shape[0]
    y = np.empty((d, len(z)))
    for i in range(len(M_all)):
        idx = np.flatnonzero(z == i)
        if idx.size:
            y[:, idx] = rng.multivariate_normal(
                M_all[i] @ theta, sigma[:, :, i], size=idx.size
            ).T
    return y


def simulate_dataset(rng, params, lengths, stateindex):
    """One bootstrap data set: one trace per entry of `lengths`."""
    M_all = selection_matrices(stateindex)
    thetas = rng.multivariate_normal(params["m"], params["S"], size=len(lengths))
    trajectories, states = [], []
    for n, T in enumerate(lengths):
        z = build_states_from_hmm(rng, params["pi"], params["transition_mat"], T)
        trajectories.append(simulate_trace(rng, z, thetas[n], params["sigma"], M_all))
        states.append(z)
    return trajectories, states, thetas


# --------------------------------------------------------------------------
# refit
# --------------------------------------------------------------------------
def initial_guess(trajectories, stateindex, params, init):
    """Starting (ug, ub, ur, A0, sigma0) for the EM."""
    Nstate = stateindex.shape[1]
    if init == "truth":
        Lg, Lb = stateindex[0].max(), stateindex[1].max()
        m = params["m"]
        return (
            m[:Lg],
            m[Lg : Lg + Lb],
            m[Lg + Lb :],
            params["transition_mat"].copy(),
            params["sigma"].copy(),
        )

    # same procedure as main_multi_hb
    ug0, ub0, ur0, sg, sb, sr = fit_gmm_levels(np.hstack(trajectories))
    sigma0 = np.zeros((3, 3, Nstate))
    for i in range(Nstate):
        sigma0[0, 0, i] = sg[stateindex[0, i] - 1] ** 2
        sigma0[1, 1, i] = sb[stateindex[1, i] - 1] ** 2
        sigma0[2, 2, i] = sr[stateindex[2, i] - 1] ** 2
    return ug0, ub0, ur0, A0_MAIN_MULTI_HB.copy(), sigma0


def run_replicate(b, seed_seq, params, lengths, stateindex, init, max_iter, out_dir):
    """Simulate + refit one replicate; writes out_dir/rep_XXXX.npz."""
    t0 = time.time()
    rng = np.random.default_rng(seed_seq)
    trajectories, _, _ = simulate_dataset(rng, params, lengths, stateindex)
    ug0, ub0, ur0, A0, sigma0 = initial_guess(trajectories, stateindex, params, init)

    # the EM prints progress; keep worker output quiet
    with contextlib.redirect_stdout(io.StringIO()):
        m, S, _, sigma, A, pi, F, *_ = expectation_maximization_multi_trace_hb(
            stateindex, ug0, ub0, ur0, A0, sigma0, trajectories, max_iter=max_iter
        )

    n_iter = len(F)
    out = Path(out_dir) / f"rep_{b:04d}.npz"
    tmp = out.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        m=m,
        S=S,
        sigma=sigma,
        transition_mat=A,
        pi=pi,
        free_energy_final=F[-1],
        n_iter=n_iter,
        converged=n_iter < max_iter,
    )
    os.replace(tmp, out)  # atomic, so a half-written file never looks finished
    return b, n_iter, time.time() - t0


# --------------------------------------------------------------------------
# confidence intervals
# --------------------------------------------------------------------------
def load_replicates(out_dir, converged_only=True):
    files = sorted(glob(str(Path(out_dir) / "rep_*.npz")))
    files = [f for f in files if not f.endswith(".tmp.npz")]
    reps = [dict(np.load(f)) for f in files]
    n_all = len(reps)
    if converged_only:
        reps = [r for r in reps if bool(r["converged"])]
    if not reps:
        raise RuntimeError(f"no usable replicates in {out_dir}")
    stacked = {k: np.stack([r[k] for r in reps]) for k in reps[0]}
    return stacked, n_all


def bootstrap_ci(draws, estimate, alpha=0.05):
    """Percentile and basic (reverse-percentile) intervals + bootstrap SE.

    draws: (B, ...) replicate estimates; estimate: original fit, shape (...).
    """
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
    return {
        "estimate": estimate,
        "boot_mean": draws.mean(axis=0),
        "bias": draws.mean(axis=0) - estimate,
        "se": draws.std(axis=0, ddof=1),
        "pct_lo": lo,
        "pct_hi": hi,
        "basic_lo": 2 * estimate - hi,
        "basic_hi": 2 * estimate - lo,
    }


def _fmt_table(name, ci, labels):
    rows = [
        f"\n## {name}",
        f"{'param':>14} {'estimate':>11} {'boot_mean':>11} {'se':>10} "
        f"{'pct_lo':>11} {'pct_hi':>11} {'basic_lo':>11} {'basic_hi':>11}",
    ]
    flat = {k: np.ravel(v) for k, v in ci.items()}
    for j, lab in enumerate(labels):
        rows.append(
            f"{lab:>14} "
            + " ".join(
                f"{flat[k][j]:>11.4g}" if k != "se" else f"{flat[k][j]:>10.4g}"
                for k in (
                    "estimate",
                    "boot_mean",
                    "se",
                    "pct_lo",
                    "pct_hi",
                    "basic_lo",
                    "basic_hi",
                )
            )
        )
    return "\n".join(rows)


def summarize(params, out_dir, stateindex, alpha=0.05, converged_only=True):
    draws, n_all = load_replicates(out_dir, converged_only)
    B = draws["m"].shape[0]
    Nstate = stateindex.shape[1]
    chans = "gbr"
    level_labels = [
        f"{chans[c]}{lev}"
        for c in range(3)
        for lev in range(1, stateindex[c].max() + 1)
    ]
    L = len(level_labels)

    results = {
        "transition_mat": bootstrap_ci(
            draws["transition_mat"], params["transition_mat"], alpha
        ),
        "pi": bootstrap_ci(draws["pi"], params["pi"], alpha),
        "m": bootstrap_ci(draws["m"], params["m"], alpha),
        "S": bootstrap_ci(draws["S"], params["S"], alpha),
        # population SD per level, sqrt(diag S); easier to read than variances
        "S_sd": bootstrap_ci(
            np.sqrt(np.diagonal(draws["S"], axis1=1, axis2=2)),
            np.sqrt(np.diag(params["S"])),
            alpha,
        ),
    }

    lines = [
        f"# Parametric bootstrap, {B} replicates used "
        f"({n_all} finished, converged_only={converged_only}), "
        f"{100 * (1 - alpha):.0f}% intervals",
        _fmt_table(
            "transition matrix A[i,j]",
            results["transition_mat"],
            [f"A[{i},{j}]" for i in range(Nstate) for j in range(Nstate)],
        ),
        _fmt_table(
            "initial distribution pi",
            results["pi"],
            [f"pi[{i}]" for i in range(Nstate)],
        ),
        _fmt_table("population mean m", results["m"], level_labels),
        _fmt_table("population SD sqrt(diag S)", results["S_sd"], level_labels),
        _fmt_table(
            "population covariance S (upper triangle)",
            {k: v[np.triu_indices(L)] for k, v in results["S"].items()},
            [
                f"S[{level_labels[i]},{level_labels[j]}]"
                for i, j in zip(*np.triu_indices(L))
            ],
        ),
    ]
    text = "\n".join(lines)
    (Path(out_dir) / "bootstrap_ci.txt").write_text(text + "\n")
    with open(Path(out_dir) / "bootstrap_ci.pkl", "wb") as f:
        pickle.dump({"ci": results, "draws": draws, "alpha": alpha}, f)
    print(text)
    return results, draws


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def load_fit(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    params = {
        k: np.asarray(d[k], float) for k in ("m", "S", "sigma", "transition_mat", "pi")
    }
    # trace lengths of the data the model was fit to
    lengths = [g.shape[1] for g in d["gamma_per"]]
    return params, lengths


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--fit", required=True, help="pickle written by main_multi_hb")
    p.add_argument(
        "--out", required=True, help="directory for replicate files + summary"
    )
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument(
        "--workers", type=int, default=None, help="default: CPUs available to this job"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument(
        "--init",
        choices=["procedure", "truth"],
        default="procedure",
        help="procedure: GMM + fixed A0 like main_multi_hb; truth: start at the fitted params",
    )
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--include-unconverged", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()

    params, lengths = load_fit(args.fit)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.summarize_only:
        print(
            f"{len(lengths)} traces, lengths {min(lengths)}-{max(lengths)} "
            f"(total {sum(lengths)} frames)"
        )
        # independent, reproducible stream per replicate: replicate b always
        # gets the same data regardless of worker count or resume order
        seeds = np.random.SeedSequence(args.seed).spawn(args.n_boot)
        todo = [
            b for b in range(args.n_boot) if not (out_dir / f"rep_{b:04d}.npz").exists()
        ]
        print(f"{args.n_boot - len(todo)} replicates already done, {len(todo)} to run")

        n_workers = args.workers or len(os.sched_getaffinity(0))
        n_workers = max(1, min(n_workers, len(todo))) if todo else 1
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [
                ex.submit(
                    run_replicate,
                    b,
                    seeds[b],
                    params,
                    lengths,
                    STATEINDEX,
                    args.init,
                    args.max_iter,
                    out_dir,
                )
                for b in todo
            ]
            for k, fut in enumerate(as_completed(futs), start=1):
                try:
                    b, n_iter, dt = fut.result()
                    print(
                        f"[{k}/{len(todo)}] rep {b}: {n_iter} iters, {dt:.0f}s "
                        f"(elapsed {time.time() - t0:.0f}s)",
                        flush=True,
                    )
                except Exception as e:  # one bad replicate shouldn't kill the run
                    print(f"[{k}/{len(todo)}] replicate failed: {e!r}", flush=True)

    summarize(
        params,
        out_dir,
        STATEINDEX,
        args.alpha,
        converged_only=not args.include_unconverged,
    )


if __name__ == "__main__":
    main()
