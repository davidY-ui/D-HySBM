#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""核验共享 W 的各阶边数比例和均值。固定标签时，每个节点对属于 C(N−2,d−2) 条候选超边。

式 (1)  P(A_e=1|σ) = Σ_{i<j∈e} p^(d)_{σ_i σ_j} / [C(N−2,d−2) C(d,2)]。
        对所有 e 求和得 E[M_d|σ] = Σ_{i<j} p^(d)_{σ_i σ_j} / C(d,2)。
式 (2)  c^(d) = N p^(d) = c₀β_d W，nᵀWn = 1，故 nᵀp^(d)n = c₀β_d/N。
式 (F1) β_d = C(d,2) m_d/m₂。共享 W 时 E[M_d|σ] / E[M₂|σ] = β_d/C(d,2)。

All archived parameters are included. No predictions or accuracy estimates
are computed here. Use --revised to also check the prior selected/ archive.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from D_realdata_W_compare import PROJECT_DIR, shared_groups, write_csv


ORDERS = np.arange(2, 6)
PAIRS = ORDERS * (ORDERS - 1) / 2
GROUP = 'g_83d6b2abb2fb733e'  # 原归档中 [[2,3,4,5]] 对应的目录


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def layer_shares(school, counts):
    # 固定标签时，E[M_d] 正比于 beta_d / C(d, 2)。共享 p 时各阶 beta_d 都为 1。
    beta = PAIRS * counts / counts[0]
    empirical = counts / counts.sum()
    tied = 1 / PAIRS
    tied /= tied.sum()
    split = beta / PAIRS
    split /= split.sum()
    return [dict(school=school, order=d, observed_count=counts[i], observed_share=empirical[i],
                 beta=beta[i], shared_p_share=tied[i], shared_W_share=split[i])
            for i, d in enumerate(ORDERS)]


def mean_affinity(path, target):
    with np.load(path, allow_pickle=False) as fit:
        n = fit['n']
        orders = fit['orders']
        p = fit['p'][orders.argsort()]
    if not np.array_equal(np.sort(orders), ORDERS) or not np.isclose(n.sum(), 1.) or np.any(n < 0):
        raise ValueError(f'阶集合或社团占比错误 {path}')
    if p.min() < 0 or p.max() > 1 or not np.allclose(p, p.transpose(0, 2, 1)):
        raise ValueError(f'亲和矩阵越界或不对称 {path}')
    if np.max(np.ptp(p / target[:, None, None], axis=0)) > 1.e-8:
        raise ValueError(f'各阶未共享同一 W {path}')
    return n @ p @ n


def check_school(school, root, revised):
    manifest = read_json(root / 'cv5' / 'split_manifest.json')
    counts = np.array([manifest['counts'][str(d)] for d in ORDERS])
    groups = shared_groups(ORDERS.tolist(), 'share')
    rows = []
    totals = np.zeros_like(counts)
    for fold in range(5):
        name = f'fold_{fold:02d}'
        with (root / 'cv5' / name / 'train.txt').open(encoding='utf-8') as f:
            observed = Counter(len(line.split()) for line in f if line.strip())
        m = np.array([observed[d] for d in ORDERS])
        if np.any(m <= 0) or any(m[i] != manifest['summary'][str(fold)][str(d)]['train_positive']
                                 for i, d in enumerate(ORDERS)):
            raise ValueError(f'训练集各阶计数与五折记录不一致 {school} {name}')
        totals += m
        target = 2 * PAIRS * m / manifest['N']**2
        for seed in (234, 235, 236):
            original = root / 'candidates' / GROUP / name / f'seed_{seed}'
            request = read_json(original / 'train_request.json')
            if (request['partition'], request['fold'], request['seed']) != (groups, fold, seed):
                raise ValueError(f'原始归档设置不一致 {original}')
            old = mean_affinity(original / 'snapshot' / 'snapshot.npz', target)
            if np.ptp(old / target) > 1.e-10:
                raise ValueError(f'原始拟合未保持阶间相对尺度 {original}')
            new = None
            if revised is not None:
                base = revised / 'selected' / f'{school}_{fold}_{seed}_w'
                cfg = read_json(base.with_suffix('.json'))
                if (cfg['school'], cfg['fold'], cfg['seed'], cfg['variant'], cfg['groups']) != (
                        school, fold, seed, 'w', groups):
                    raise ValueError(f'修订版归档设置不一致 {base}')
                new = mean_affinity(base.with_suffix('.npz'), target)
                if np.max(abs(new / target - 1)) > 1.e-10:
                    raise ValueError(f'修订版平均亲和量未达到目标 {base}')

            for i, d in enumerate(ORDERS):
                rows.append(dict(school=school, fold=fold + 1, seed=seed, order=d, train_edges=m[i],
                                 target_p=target[i], old_mean_p=old[i],
                                 revised_mean_p=new[i] if new is not None else '',
                                 old_ratio=old[i] / target[i],
                                 revised_ratio=new[i] / target[i] if new is not None else ''))
    if not np.array_equal(totals, 4 * counts):
        raise ValueError(f'五折训练计数和完整图不一致 {school}')
    for key in ('old_ratio', 'revised_ratio'):
        if rows[0][key] != '':
            values = np.array([row[key] for row in rows]).reshape(15, 4).mean(axis=1)
            print(f'{school} {key} {values.mean():.6f} ± {values.std(ddof=1):.6f}')
    return layer_shares(school, counts), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--project-dir', type=Path, default=PROJECT_DIR)
    parser.add_argument('--revised', type=Path, help='前次三模型实验的根目录，包含 selected 子目录')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    data = args.project_dir / 'data' / 'processed_input'
    output = args.output or data / 'CTP_revision' / 'scale'
    shares, audit = [], []
    for school, source in [('high', 'highschool'), ('primary', 'primary')]:
        layers, records = check_school(school, data / f'paper_group_search_{source}', args.revised)
        shares.extend(layers)
        audit.extend(records)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'layer_shares.csv', shares[0].keys(), shares)
    write_csv(output / 'mean_affinities.csv', audit[0].keys(), audit)
    print('Scale diagnostics:', output)


if __name__ == '__main__':
    main()
