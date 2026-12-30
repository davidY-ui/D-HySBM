"""Measure cross-order covariance and the dynamic field in finite-graph BP."""

import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np

from src.model.numerical import (
    compute_r_star,
    fixed_budget_beta,
    growth_signal_compensation,
    lambda_signal,
)


# 与信号补偿实验共用同一参数化。这里固定二、三阶和四社团。
K = 4
C0 = 10.0
KBAR_H = 8.0
X = 2.0
BETA = fixed_budget_beta(d=3, x=X, c0=C0, kbar_h=KBAR_H)
LAYER_MEAN = (C0 * BETA[2], C0 * BETA[3])
STAR = compute_r_star(d=3, K=K, kbar_h=KBAR_H)
R_STAR = STAR["r_star"]
EPS_VALUES = (0.24, STAR["eps0"], 0.40)
STEPS = 4
PROBES = 2
MASTER_SEED = 194327


def get_root_save_dir(project_dir):
    return os.path.join(project_dir, "data", "processed_input", "CTP_revision", "cross_order")


def unrank(ranks, n, d):
    """Inverse colex combinadic on distinct d-subsets of range(n)."""
    ids = np.arange(n, dtype=np.int64)
    rank = ranks.copy()
    result = np.empty((len(ranks), d), dtype=np.int64)
    for k in range(d, 1, -1):
        choose = ids * (ids - 1) // 2
        if k == 3:
            choose = choose * (ids - 2) // 3
        index = np.searchsorted(choose, rank, side="right") - 1
        result[:, k - 1] = index
        rank -= choose[index]
    result[:, 0] = rank
    return result


def sample_layer(labels, d, mean, signal, rng):
    """Bernoulli thinning of uniform distinct subsets at the maximum rate."""
    n = len(labels)
    candidates = math.comb(n, d)
    c_in = mean * (1 + (K - 1) * signal)
    c_out = mean * (1 - signal)
    pairs = tuple(itertools.combinations(range(d), 2))
    p_max = c_in / (n * math.comb(n - 2, d - 2))
    n_propose = rng.binomial(candidates, p_max)
    ranks = rng.choice(candidates, size=n_propose, replace=False)
    proposals = unrank(ranks, n, d)
    matches = sum((labels[proposals[:, i]] == labels[proposals[:, j]]).astype(int)
                  for i, j in pairs)
    keep_prob = (len(pairs) * c_out + (c_in - c_out) * matches) / (len(pairs) * c_in)
    return proposals[rng.random(n_propose) < keep_prob]


class FactorGraph:
    def __init__(self, n, pairs, triples, signals):
        self.n = n
        self.edges = (pairs, triples)
        self.inc = np.concatenate([edge.ravel() for edge in self.edges])
        self.split = pairs.size
        self.theta = (signals[0], signals[1] / 3)
        self.field_scale = sum(c * theta for c, theta in zip(LAYER_MEAN, self.theta))

    def reduce_factors(self, blocks):
        """S_d for each directed cavity, plus corresponding full node sums."""
        totals = []
        for edges, f in zip(self.edges, blocks):
            total = np.column_stack([np.bincount(edges.ravel(), f[:, j], minlength=self.n)
                                     for j in range(K)])
            totals.append(total)
        s2, s3 = [total[self.inc] for total in totals]
        s2[:self.split] -= blocks[0]
        s3[self.split:] -= blocks[1]
        return s2, s3, totals[0] + totals[1]

    def observe(self, cavity, nonlinear=False):
        """Observed-factor responses; linear units are probability perturbations."""
        q2 = cavity[:self.split].reshape(-1, 2, K)
        q3 = cavity[self.split:].reshape(-1, 3, K)
        pair = self.theta[0] * q2[:, ::-1]
        left = np.roll(q3, 1, axis=1)
        right = np.roll(q3, -1, axis=1)
        triple = self.theta[1] * (left + right)
        if nonlinear:
            # 式 (D1)  设 u=q−1/K、v=s−1/K，Φ₂=1+Kλ₂u，
            # Φ₃/3=1+(Kλ₃/3)(u+v+uᵀv)。最后一项来自两个子节点的配对。
            triple += self.theta[1] * (left * right).sum(axis=2, keepdims=True)
            pair = np.log1p(K * pair)
            triple = np.log1p(K * triple)
        return self.reduce_factors((pair.reshape(-1, K), triple.reshape(-1, K)))

    def update(self, cavity, node, nonlinear=False):
        pair, triple, full = self.observe(cavity, nonlinear)
        # 场只读上一步的节点边际；空腔与节点边际同步更新。
        field = self.field_scale * node.mean(axis=0)
        if nonlinear:
            new_cavity = softmax_delta(pair + triple - K * field)
            return new_cavity, softmax_delta(full - K * field)
        return pair + triple - field, full - field, pair, triple, field


def softmax_delta(log_weights):
    weights = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True) - 1 / K


def check_full_equations():
    """枚举标签核对式 (3a)–(3c)，每个消息向量均按社团归一化。

    q̂_{e→i}(a) ∝ Σ_{t_{e∖i}} π_e(a,t_{e∖i}) ∏_{j∈e∖i} q_{j→e}(t_j)。
    q_{i→e}(a) ∝ n_a exp(−h(a)) ∏_{f∈∂i∖e} q̂_{f→i}(a)。
    节点边际 q_i(a) 使用 ∂i 中的全部因子，即 q_i(a) ∝ n_a exp(−h(a)) ∏_{f∈∂i} q̂_{f→i}(a)。
    """
    rng = np.random.default_rng(7150)
    signals = sample_signals(0.24)
    # Includes a repeated node pair across two different triples and an isolate.
    graph = FactorGraph(7, np.array([[0, 1], [1, 4], [2, 5]]),
                        np.array([[0, 1, 3], [0, 1, 4], [1, 2, 5]]), signals)
    cavity = rng.dirichlet(np.ones(K), size=len(graph.inc))
    node = rng.dirichlet(np.ones(K), size=graph.n)
    factors = []
    senders = []
    ptr = 0
    for edges, lam in zip(graph.edges, signals):
        for e in edges:
            d = len(e)
            block = np.zeros((d, K))
            for assignment in itertools.product(range(K), repeat=d):
                strength = sum(1-lam + K*lam*(a == b)
                               for a,b in itertools.combinations(assignment, 2))
                for i in range(d):
                    product = math.prod(cavity[ptr+j, assignment[j]]
                                        for j in range(d) if j != i)
                    block[i, assignment[i]] += strength * product
            factors.extend(block)
            senders.extend(e)
            ptr += d
    field = np.zeros(K)
    for d, mean, lam in zip((2, 3), LAYER_MEAN, signals):
        w = np.full((K, K), 1-lam) + K*lam*np.eye(K)
        field += mean / math.comb(d, 2) * (w @ node.mean(axis=0))
    q0 = np.exp(-field) / K
    brute = []
    for targets in (list(enumerate(senders)), [(-1,i) for i in range(graph.n)]):
        posterior = []
        for excluded, target in targets:
            q = q0.copy()
            for index, response in enumerate(factors):
                if senders[index] == target and index != excluded:
                    q *= response
            posterior.append(q/q.sum())
        brute.append(np.array(posterior))
    actual = graph.update(cavity-1/K, node-1/K, nonlinear=True)
    error = max(np.max(np.abs(a+1/K-b)) for a,b in zip(actual, brute))
    assert error < 1e-12, error
    return error


def perturb(rng, count):
    noise = rng.standard_normal((count, K))
    noise -= noise.mean(axis=1, keepdims=True)
    return noise / np.linalg.norm(noise, axis=1, keepdims=True)


def mean_square(a):
    return np.einsum("ij,ij->", a, a) / len(a)


def sample_signals(eps):
    return lambda_signal(eps, K), lambda_signal(eps ** R_STAR, K)


def one_graph(n, setting, graph_index, seed=MASTER_SEED):
    eps = EPS_VALUES[setting]
    ss = np.random.SeedSequence([seed, n, setting, graph_index])
    graph_seed, *probe_seeds = ss.spawn(PROBES + 1)
    rng = np.random.default_rng(graph_seed)
    # 两层共用同一组植入标签，每个图样本的两组扰动也共用同一张图。
    labels = rng.integers(0, K, n)
    signals = sample_signals(eps)
    edges = [sample_layer(labels, d, c, signal, rng)
             for d, c, signal in zip((2, 3), LAYER_MEAN, signals)]
    graph = FactorGraph(n, *edges, signals)
    g = growth_signal_compensation(eps, d=3, x=X, r=R_STAR, K=K, kbar_h=KBAR_H)
    # Exact conditional first-generation prediction on this graph for iid
    # isotropic unit boundary messages when freezing the initial uniform field.
    weights = [np.bincount(e.ravel(), minlength=n)[graph.inc].mean() - e.size / len(graph.inc)
               for e in edges]
    graph_g = sum(d_minus_one * weight * theta ** 2 for d_minus_one, weight, theta
                  in zip((1, 2), weights, graph.theta))
    for probe, probe_seed in enumerate(probe_seeds):
        prng = np.random.default_rng(probe_seed)
        cavity = perturb(prng, len(graph.inc))
        node = perturb(prng, n)
        for step in range(1, STEPS + 1):
            incoming = mean_square(cavity)
            new_cavity, new_node, s2, s3, field = graph.update(cavity, node)
            v2, v3 = mean_square(s2), mean_square(s3)
            cross = 2 * (np.einsum("ij,ij->", s2, s3) / len(s2))
            # 同时保留未中心化交叉项和 2 tr Cov(S2,S3)，避免混淆二者。
            cov = cross - 2 * np.dot(s2.mean(axis=0), s3.mean(axis=0))
            gain = mean_square(new_cavity) / incoming
            frozen_gain = mean_square(s2 + s3) / incoming
            yield dict(n=n, eps=eps, graph=graph_index, probe=probe, step=step,
                       pair_edges=len(edges[0]), triple_edges=len(edges[1]),
                       g_theory=g, graph_first_pred=graph_g, gain=gain,
                       gain_minus_g=gain-g, layer2=v2/incoming, layer3=v3/incoming,
                       cross_raw_over_v=cross/incoming, cross_cov_over_v=cov/incoming,
                       cov_fraction=cov/(v2+v3), field_gain_delta=gain-frozen_gain,
                       field_energy_over_v=np.dot(field, field)/incoming,
                       field_rms_over_rms_in=math.sqrt(np.dot(field, field)/incoming))
            cavity, node = new_cavity, new_node


def validate():
    # Test all 2/3-subsets for uniqueness, bounds and order of vertices.
    for d in (2, 3):
        subsets = unrank(np.arange(math.comb(9, d)), 9, d)
        assert set(map(tuple, subsets)) == set(itertools.combinations(range(9), d))
    rng = np.random.default_rng(2945)
    labels = rng.integers(0, K, 320)
    signals = sample_signals(STAR["eps0"])
    graph = FactorGraph(len(labels), *(sample_layer(labels, d, c, signal, rng)
                                       for d, c, signal in zip((2, 3), LAYER_MEAN, signals)),
                        signals)
    noise = perturb(rng, len(graph.inc))
    node = perturb(rng, graph.n)
    delta = 1e-5
    plus = (noise*delta, node*delta)
    minus = (-noise*delta, -node*delta)
    errors = []
    for step in range(1, STEPS+1):
        noise, node, *_ = graph.update(noise, node)
        plus = graph.update(*plus, nonlinear=True)
        minus = graph.update(*minus, nonlinear=True)
        errors.append(max(np.linalg.norm((p-m)/(2*delta)-v)/np.linalg.norm(v)
                          for p,m,v in zip(plus, minus, (noise, node))))
    assert max(errors) < 1e-6, errors
    return errors


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate_summary(rows, N_list, num_graphs):
    """Average probes on each graph before forming pointwise 95% t intervals."""
    if num_graphs == 24:
        t_975 = 2.06865761041904  # t(23), same as the archived experiment.
    else:
        from scipy.stats import t
        t_975 = t.ppf(0.975, df=num_graphs - 1)

    metrics = ["gain", "gain_minus_g", "graph_first_pred", "layer2", "layer3",
               "cross_raw_over_v", "cross_cov_over_v", "cov_fraction",
               "field_gain_delta", "field_energy_over_v", "field_rms_over_rms_in"]
    summary = []
    for n, eps, step in itertools.product(N_list, EPS_VALUES, range(1, STEPS + 1)):
        subset = [r for r in rows if (r["n"], r["eps"], r["step"]) == (n, eps, step)]
        result = dict(n=n, eps=eps, step=step, graphs=num_graphs, probes_per_graph=PROBES,
                      g_theory=subset[0]["g_theory"])
        for metric in metrics:
            clustered = [np.mean([r[metric] for r in subset if r["graph"] == g])
                         for g in range(num_graphs)]
            mean = np.mean(clustered)
            margin = t_975 * np.std(clustered, ddof=1) / math.sqrt(num_graphs)
            result.update({metric: mean, metric+"_lo": mean-margin, metric+"_hi": mean+margin})
        summary.append(result)
    return summary


def main(project_dir, N_list, num_graphs=24, seed=MASTER_SEED, root_save_dir=None):
    if not len(N_list) or min(N_list) < 32 or len(set(N_list)) != len(N_list):
        raise ValueError("N_list 需要互异的节点数，且 N >= 32。")
    if num_graphs < 2:
        raise ValueError("每组至少需要两张独立图。")
    if root_save_dir is None:
        root_save_dir = get_root_save_dir(project_dir)
    output = Path(root_save_dir)
    output.mkdir(parents=True, exist_ok=True)

    print("STAGE 1: CHECK FULL BP AND THE LINEAR RESPONSE")
    exact_error = check_full_equations()
    errors = validate()
    print("STAGE 2: FINITE-GRAPH PROPAGATION")
    rows = []
    for n, i in itertools.product(N_list, range(len(EPS_VALUES))):
        for index in range(num_graphs):
            rows.extend(one_graph(int(n), i, index, seed))
        print(f"N={n} eps={EPS_VALUES[i]:.6f} finished", flush=True)

    print("STAGE 3: AGGREGATE OVER INDEPENDENT GRAPHS")
    write_rows(output / "probe_results.csv", rows)
    write_rows(output / "summary.csv", aggregate_summary(rows, N_list, num_graphs))
    checks = dict(
        central_difference_relative_errors=errors, delta=1e-5,
        full_bp_vs_enumeration_max_abs_error=exact_error,
        enumeration="all 36 pairs and 84 triples of 9 nodes recovered",
        graph_count=num_graphs * len(N_list) * len(EPS_VALUES), rows=len(rows),
        master_seed=int(seed), numpy_version=np.__version__,
        N_list=list(map(int, N_list)), num_graphs=num_graphs, probes=PROBES, steps=STEPS,
        K=K, d=3, c0=C0, x=X, kbar_h=KBAR_H, layer_mean=LAYER_MEAN,
        r_star=R_STAR, eps_list=EPS_VALUES,
    )
    (output / "validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    return str(output / "summary.csv")


if __name__ == "__main__":
    project_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="小规模试跑，默认另存到 smoke 子目录")
    parser.add_argument("--output", help="输出目录")
    args = parser.parse_args()

    N_list = [500, 2000, 8000]
    num_graphs = 24
    seed = MASTER_SEED
    root_save_dir = args.output or get_root_save_dir(project_dir)
    if args.smoke:
        N_list = [128]
        if not args.output:
            root_save_dir = os.path.join(root_save_dir, "smoke")

    summary_file = main(
        project_dir=project_dir,
        N_list=N_list,
        num_graphs=num_graphs,
        seed=seed,
        root_save_dir=root_save_dir,
    )
    print("Summary:", summary_file)
