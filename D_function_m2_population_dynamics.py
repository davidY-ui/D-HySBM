"""Locate the Appendix D transition and compare it with the signal-compensation theory."""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np

from src.model.numerical import (
    compute_epsilon_c_signal,
    compute_r_star,
    fixed_budget_beta,
)
from src.model.population_dynamics import population_backend, summarize_population


def get_root_save_dir(project_dir, d, K, c0, kbar_h):
    return os.path.join(
        project_dir,
        "data",
        "population_dynamics",
        f"D2_{d}_K{K}_c0{c0:g}_kbar{kbar_h:g}",
    )


def get_case_save_dir(root_save_dir, r, x, seed):
    return os.path.join(
        root_save_dir,
        f"r{r:.6f}",
        f"x{x:.12g}_seed{seed}",
    )


def search_one_case(
    run_population,
    x,
    r,
    seed,
    eps_range,
    num_bisections,
    search_size,
    search_steps,
    confirm_list,
    weak_strength,
):
    """Find the transition using only population updates. No G or eps_theory here."""
    records = []

    def run_one(phase, eps, seed_pd, strength, size, steps):
        trajectory = run_population(
            x=x, eps=eps, r=r, seed=seed_pd, strength=strength,
            size=size, steps=steps, every=20,
        )
        result = {
            "phase": phase, "x": x, "r": r, "eps": eps,
            "seed": seed_pd, "strength": strength, "size": size, "steps": steps,
            **summarize_population(trajectory, steps),
        }
        records.append(result)
        return result

    # Use short weak-start trajectories only to locate the bracket.
    lo, hi = eps_range
    spacing = (hi - lo) / 2**num_bisections
    for i in range(num_bisections):
        mid = (lo + hi) / 2.0
        trial = run_one("search", mid, seed + i, weak_strength, search_size, search_steps)
        if trial["m"] > weak_strength**2:
            lo = mid
        else:
            hi = mid

    def confirm_endpoint(eps, left):
        # Confirm the left endpoint from a weak start and the right from a fully informative start.
        for offset in range(3):
            point = eps + (-1 if left else 1) * offset * spacing
            if not 0.0 < point <= 1.0:
                break
            for j, (size, steps) in enumerate(confirm_list):
                seed_pd = seed + (30 if left else 20) + 3 * offset + j
                row = run_one(
                    "confirm", point, seed_pd,
                    weak_strength if left else 1.0, size, steps,
                )
                positive = row["state"] == "positive_plateau"
                decaying = row["state"] in ("decaying", "vanished")
                if (left and positive) or (not left and decaying):
                    return row
                if (left and decaying) or (not left and positive and row["tail_ratio"] > 0.92):
                    break
        raise RuntimeError(f"Unconfirmed endpoint. Increase the iteration budget or widen the scan. r={r}, x={x}, eps={eps}")

    left = confirm_endpoint(lo, left=True)
    right = confirm_endpoint(hi, left=False)
    return left, right, records


def loop_population_dynamics(
    root_save_dir,
    r_list,
    x_list,
    seed_list,
    backend,
    cuda_arch="native",
    **search_params,
):
    if len(seed_list) != len(r_list):
        raise ValueError("Specify one starting seed per r.")
    if not 1 <= search_params["num_bisections"] <= 20 or not 1 <= len(search_params["confirm_list"]) <= 3:
        raise ValueError("Use 1 to 20 bisections and 1 to 3 confirmation budgets.")
    lo, hi = search_params["eps_range"]
    if not 0 <= lo < hi <= 1 or not 0 < search_params["weak_strength"] < 1:
        raise ValueError("Invalid eps_range or weak_strength.")
    seeds = sorted(int(s) + j * 100 for s in seed_list for j in range(len(x_list)))
    if not seeds or seeds[0] < 0 or seeds[-1] > 2**31 - 40 or np.any(np.diff(seeds) < 40):
        raise ValueError("Seed ranges must be disjoint and fit in a signed 32-bit integer.")

    cases = []
    with population_backend(backend, cuda_arch=cuda_arch) as run_population:
        for r, seed_r in zip(r_list, seed_list):
            for j, x in enumerate(x_list):
                seed = int(seed_r) + j * 100
                save_dir = get_case_save_dir(root_save_dir, r, x, seed)
                os.makedirs(save_dir, exist_ok=True)
                print(f"\nr={r:.8f}, x={x:g}, seed={seed}", flush=True)

                left, right, records = search_one_case(
                    run_population=run_population,
                    x=float(x),
                    r=float(r),
                    seed=seed,
                    **search_params,
                )
                case = {
                    "r": float(r), "x": float(x), "seed": seed,
                    "backend": backend, "search_params": search_params,
                    "left": left, "right": right, "runs": records,
                }
                with open(os.path.join(save_dir, "population_info.json"), "w", encoding="utf-8") as f:
                    json.dump(case, f, ensure_ascii=False, indent=4, allow_nan=False)
                cases.append(case)
                print(f"eps_pd = [{left['eps']:.9f}, {right['eps']:.9f}]", flush=True)

    return cases


def aggregate_r_summaries(root_save_dir, cases, r_list, x_list, K, d, c0, kbar_h):
    """Write one (r, x) summary and the complete search diagnostics."""
    summary_dir = os.path.join(root_save_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)
    summary_file = os.path.join(
        summary_dir,
        f"final_results_population_dynamics_ALLR_D2_{d}_K{K}_c0{c0:g}_kbar{kbar_h:g}.npz",
    )
    by_case = {(row["r"], row["x"]): row for row in cases}
    grid = [(float(r), float(x)) for r in r_list for x in x_list]
    if len(by_case) != len(grid) or len(cases) != len(grid) or set(grid) != set(by_case):
        raise ValueError("Missing or duplicate (r, x) results.")

    output = []
    for r, x in grid:
        case = by_case[r, x]
        left, right = case["left"], case["right"]
        if left["state"] != "positive_plateau" or right["state"] not in ("decaying", "vanished"):
            raise ValueError(f"Unconfirmed endpoint for r={r}, x={x}")
        if not left["eps"] < right["eps"]:
            raise ValueError("Invalid bracket ordering.")

        eps_pd = (left["eps"] + right["eps"]) / 2.0
        eps_theory = compute_epsilon_c_signal(
            d=d, x=x, r=r, K=K, kbar_h=kbar_h, tol=1e-15,
        )
        beta = fixed_budget_beta(d=d, x=x, c0=c0, kbar_h=kbar_h)
        output.append({
            "r": r, "x": x,
            "eps_pd_low": left["eps"], "eps_pd_high": right["eps"],
            "eps_pd": eps_pd, "eps_theory": eps_theory,
            "delta_eps": eps_pd - eps_theory,
            "contains_theory": left["eps"] <= eps_theory <= right["eps"],
            "Q_left": left["Q"], "Q_right": right["Q"],
            "seed_left": left["seed"], "seed_right": right["seed"],
            "beta_2": beta[2], "beta_d": beta[d],
        })

    for name, rows in (
        ("pd_brackets.csv", output),
        ("search_runs.csv", [trial for case in cases for trial in case["runs"]]),
    ):
        with open(os.path.join(summary_dir, name), "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    shape = (len(r_list), len(x_list))
    arrays = {
        key: np.asarray([row[key] for row in output]).reshape(shape)
        for key in output[0] if key not in ("r", "x")
    }
    np.savez_compressed(
        summary_file,
        K=K, d=d, c0=c0, kbar_h=kbar_h,
        r_list=r_list, r_values=r_list, x_list=x_list,
        r_star=compute_r_star(d=d, K=K, kbar_h=kbar_h)["r_star"],
        backend=cases[0]["backend"],
        search_params=json.dumps(cases[0]["search_params"]),
        **arrays,
    )
    print(f"Intervals containing G=1: {arrays['contains_theory'].sum()}/{len(grid)}")
    print(f"Max absolute midpoint deviation: {np.max(np.abs(arrays['delta_eps'])):.8g}")
    return summary_file


def main(
    project_dir, K, d, c0, kbar_h, r_list, x_list, seed_list, backend, output_dir=None, **search_params,
):
    if (K, d, kbar_h) != (4, 3, 8.0):
        raise ValueError("This recursion requires K=4, d=3, kbar_h=8.")
    if c0 <= 0 or not np.isfinite(c0) or not np.all(np.isfinite(r_list)) or not np.all(np.isfinite(x_list)):
        raise ValueError("Invalid c0, r_list or x_list.")
    if np.any(np.asarray(r_list) <= 0) or np.any(np.asarray(x_list) < 0):
        raise ValueError("Require r > 0 and x >= 0.")
    root_save_dir = output_dir or get_root_save_dir(project_dir, d, K, c0, kbar_h)

    print("========================================")
    print("STAGE 1: POPULATION DYNAMICS")
    print("========================================")
    cases = loop_population_dynamics(
        root_save_dir=root_save_dir,
        r_list=r_list,
        x_list=x_list,
        seed_list=seed_list,
        backend=backend,
        **search_params,
    )
    print("\nSTAGE 2: AGGREGATE ALL r AND COMPARE WITH G=1")
    return aggregate_r_summaries(root_save_dir, cases, r_list, x_list, K, d, c0, kbar_h)


def cli(argv=None):
    parser = argparse.ArgumentParser(
        description="Appendix D population dynamics for K=4 and orders 2 and 3. "
                    "The default is a short CPU example, not the paper scan."
    )
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu",
                        help="Both backends require NumPy and SciPy. CUDA also compiles the worker locally.")
    parser.add_argument("--cuda-arch", default="native", help="CUDA target (default: native).")
    parser.add_argument("--full", action="store_true",
                        help="Reproduce all 12 cases with the paper settings. Very slow on CPU.")
    parser.add_argument("--output-dir", type=Path, default=Path("pd_runs"),
                        help="Parent folder for new runs (default: ./pd_runs).")
    args = parser.parse_args(argv)
    if args.backend == "cpu" and args.cuda_arch != "native":
        parser.error("--cuda-arch requires --backend cuda")

    K, d, c0, kbar_h = 4, 3, 10.0, 8.0
    if args.full:
        mode = "full"
        r_star = compute_r_star(d=d, K=K, kbar_h=kbar_h)["r_star"]
        r_list, x_list = [1.0, r_star, 3.0], [0.5, 4.0, 8.0, 20.0]
        seed_list = [1806000, 1805000, 1807000]
        params = dict(eps_range=(0.10, 0.45), num_bisections=9, weak_strength=0.005,
                      search_size=65536, search_steps=800,
                      confirm_list=[(131072, 8000), (262144, 24000), (262144, 64000)])
        print("Full scan: 12 cases, up to 262144 particles and 64000 steps per confirmation.")
        if args.backend == "cpu":
            print("The full NumPy scan is computationally expensive. Omit --full for a quick check.")
    else:
        mode = "demo"
        r_list, x_list, seed_list = [1.0], [4.0], [1806100]
        params = dict(eps_range=(0.10, 0.40), num_bisections=2, weak_strength=0.005,
                      search_size=512, search_steps=100, confirm_list=[(512, 100), (1024, 200)])
        print("Demo only: a coarse test of the search and output, not a threshold estimate for the paper.")

    parent = args.output_dir.expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = parent / f"{mode}_{args.backend}_{stamp}"
    output.mkdir()
    print(f"Backend: {args.backend}\nOutput: {output}", flush=True)
    metadata = dict(mode=mode, backend=args.backend, python=platform.python_version(),
                    numpy=np.__version__, K=K, d=d, kbar_h=kbar_h, c0=c0, seed_list=seed_list,
                    r_list=r_list, x_list=x_list, search_params=params)
    if args.backend == "cuda":
        metadata["cuda_arch"] = args.cuda_arch
    (output / "settings.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    try:
        summary_file = main(
            project_dir=parent, output_dir=output, K=K, d=d, c0=c0, kbar_h=kbar_h,
            r_list=r_list, x_list=x_list, seed_list=seed_list, backend=args.backend,
            cuda_arch=args.cuda_arch, **params,
        )
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Run failed: {exc}\n")
    print("Summary:", summary_file)
    return summary_file


if __name__ == "__main__":
    cli()
