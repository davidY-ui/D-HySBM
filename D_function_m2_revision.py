"""Eq. (11) budget comparison and matched weak/strong starts for Appendix D.

式 (11)  χ_d = 2/[d(d−1)]，γ_D = (Σ_{d=2}^D χ_d²)^(−1/2)，γ_∞ = (4π²/3−12)^(−1/2)。
固定总关联预算的对照取 γ_D √H_{D−1}，其中 H_{D−1} = Σ_{d=2}^D 1/(d−1)。

The independent bisection remains in D_function_m2_population_dynamics.py.
The points below use G=1 to choose where to check initialization dependence.
"""

import argparse
import csv
import math
import os
from collections import defaultdict
from statistics import fmean

import numpy as np

from src.model.numerical import (
    compute_epsilon_c_signal,
    compute_r_star,
    growth_signal_compensation,
)
from src.model.population_dynamics import population_backend, summarize_population


def compute_budget_comparison(max_order):
    """Critical signal relative to order 2 for equal signals over orders 2,...,D."""
    if max_order < 2:
        raise ValueError("max_order 必须大于等于 2。")
    d = np.arange(2, max_order + 1, dtype=float)
    chi = 2.0 / (d * (d - 1.0))
    incidence = np.cumsum(1.0 / (d - 1.0))
    gamma = 1.0 / np.sqrt(np.cumsum(chi**2))
    # 固定总平均关联数时，每阶平均亲和须再除以 H_{D-1}。
    return [
        dict(
            max_order=int(order), incidence_multiplier=h,
            signal_ratio_fixed_layer=g, signal_ratio_fixed_incidence=g * np.sqrt(h),
        )
        for order, h, g in zip(d, incidence, gamma)
    ]


def paired_cases():
    """Original 136 runs at 32 points for K=4, D={2,3}, kbar_h=8."""
    r_star = compute_r_star(d=3, K=4, kbar_h=8.0)["r_star"]
    x_list = [0.5, 4.0, 8.0, 20.0]
    # 每个正负偏移都分别用弱信息和全信息初值。加密时保留原来的反向种子。
    settings = [
        (1.0, 0.001, 793710, 2),
        (r_star, 0.0005, 792710, 3),
        (3.0, 0.001, 794710, 2),
        (r_star, 0.00025, 852300, 3),
    ]
    for r, width, base, repeats in settings:
        for j, x in enumerate(x_list):
            eps_ks = compute_epsilon_c_signal(3, x, r, K=4, kbar_h=8.0, tol=1e-15)
            for rep in range(repeats):
                starts = [(-1, .02), (1, 1.), (-1, 1.), (1, .02)]
                particles = 65536
                if width == 0.00025:
                    starts = [(-1, .005), (1, 1.)] if rep < 2 else [(-1, 1.), (1, .005)]
                    particles = 131072
                for k, (sign, strength) in enumerate(starts):
                    eps = eps_ks + sign * width
                    gain = growth_signal_compensation(eps, 3, x, r, K=4, kbar_h=8.0)
                    steps = max(1200, 100 * math.ceil(17.0 / (100 * abs(math.log(gain)))))
                    yield dict(
                        r=r, x=x, eps_ks=eps_ks, offset=sign * width, eps=eps,
                        strength=strength, particles=particles, steps=steps,
                        seed=base + 100 * rep + 10 * j + k,
                    )


def loop_paired_starts(cases, backend):
    rows = []
    with population_backend(backend) as run_population:
        for case in cases:
            print("Running seed", case["seed"], flush=True)
            path = run_population(
                x=case["x"], eps=case["eps"], r=case["r"], seed=case["seed"],
                strength=case["strength"], size=case["particles"], steps=case["steps"], every=20,
            )
            result = summarize_population(path, case["steps"])
            rows.append(dict(
                **case, tail_Q=result["Q"], tail_m=result["m"],
                tail_direct_Q=result["direct_Q"], tail_ratio_m=result["tail_ratio"],
                diagnosis=result["state"],
            ))
    return rows


def aggregate_paired_starts(rows):
    groups = defaultdict(lambda: defaultdict(list))
    seeds = set()
    for row in rows:
        # 两个独立十进制加密点的 eps 不相同，不能互相配对。
        if row.get("series") == "decimal":
            continue
        key = tuple(float(row[k]) for k in ("r", "x", "eps_ks", "offset", "eps"))
        strength = float(row["strength"])
        seed = int(row["seed"])
        if seed in seeds or not 0 < strength <= 1 or abs(key[4] - key[2] - key[3]) > 1e-14:
            raise ValueError(f"重复种子或初值参数错误，seed={seed}")
        seeds.add(seed)
        groups[key][strength].append(row)

    output = []
    for (r, x, ks, offset, eps), starts in sorted(groups.items()):
        if len(starts) != 2 or 1.0 not in starts:
            raise ValueError(f"缺少同参数下的弱初值或强初值，r={r}, x={x}, eps={eps}")
        out = dict(r=r, x=x, eps_ks=ks, offset=offset, eps=eps)
        for label, strength in zip(("weak", "strong"), sorted(starts)):
            runs = starts[strength]
            out[label + "_strength"] = strength
            out[label + "_n"] = len(runs)
            out[label + "_Q"] = fmean(float(t["tail_Q"]) for t in runs)
            out[label + "_m"] = fmean(float(t["tail_m"]) for t in runs)
            out[label + "_states"] = "|".join(sorted({t["diagnosis"] for t in runs}))
            out[label + "_seeds"] = "|".join(str(t["seed"]) for t in runs)
        out["same_single_state"] = (
            out["weak_states"] == out["strong_states"]
            and out["weak_states"] in ("positive_plateau", "decaying", "vanished")
        )
        output.append(out)
    return output


def save_results(save_dir, name, rows):
    if not rows:
        raise ValueError(f"没有可写入 {name} 的结果。")
    os.makedirs(save_dir, exist_ok=True)
    file = os.path.join(save_dir, name)
    with open(file, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", file)


if __name__ == "__main__":
    project_dir = os.path.dirname(os.path.abspath(__file__))
    root_save_dir = os.path.join(project_dir, "data", "processed_input", "CTP_revision", "theory")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=root_save_dir)
    parser.add_argument("--max-order", type=int, default=100)
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--paired", action="store_true", help="重算 136 条强弱初值轨迹。")
    group.add_argument("--diagnostics", help="直接汇总已有 run_diagnostics.csv 或 pd_paired_runs.csv。")
    args = parser.parse_args()

    save_results(args.output_dir, "budget_comparison.csv", compute_budget_comparison(args.max_order))
    if args.paired or args.diagnostics:
        if args.paired:
            rows = loop_paired_starts(paired_cases(), args.backend)
            save_results(args.output_dir, "pd_paired_runs.csv", rows)
        else:
            with open(args.diagnostics, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        pairs = aggregate_paired_starts(rows)
        save_results(args.output_dir, "paired_initializations.csv", pairs)
        print("Resolved and matching:", sum(t["same_single_state"] for t in pairs), "/", len(pairs))
