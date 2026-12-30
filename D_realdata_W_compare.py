#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare paper-w fits on the archived school splits and full graphs.

python D_realdata_W_compare.py --dry-run
python D_realdata_W_compare.py --mode w-share w-differ --n-jobs 8
python D_realdata_W_compare.py --summarize path/to/runs.csv

For the original training-only comparison, put --legacy first.
python D_realdata_W_compare.py --legacy --help
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
from functools import lru_cache
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean, stdev
import subprocess
import sys
import time

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
from src.model.realdata_modes import MODE_HELP, MODES
from realdata_group_search import (_close, _fitted_arrays, load_validation, sample_negative_edges,
                                   score_fit)


PROJECT_DIR = Path(__file__).resolve().parent
DATA = PROJECT_DIR / 'data/processed_input'
SCHOOLS = {
    'high': ('paper_group_search_highschool', 'high_school.npz', 'high_school_cv5/W_compare_all'),
    'primary': ('paper_group_search_primary', 'primary_school/primary_school.npz',
                'primary_school/W_compare_primary_school_all_em100_drop08'),
}
TRAIN = ('em_iter', 'mp_iter', 'em_thresh', 'mp_thresh', 'mp_patience', 'dropout',
         'dropout_vertex', 'dropout_vertex_FVS', 'dropout_vertex_rest', 'dropout_FVS')
ORDERS = [2, 3, 4, 5]


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def write_csv(path, fields, rows):
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def shared_groups(orders, sharing):
    return [list(orders)] if sharing == 'share' else [[int(d)] for d in orders]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def prepare_rust(output):
    """Use the installed extension or the matching local wheel supplied by this project."""
    from importlib.util import find_spec
    from zipfile import ZipFile

    package = find_spec('rust_hysbm')
    if package is not None and package.origin:
        return
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wheels = list((PROJECT_DIR / 'rust_hysbm/wheels').glob(f'*-{tag}-{tag}-win_amd64.whl'))
    if sys.platform != 'win32' or len(wheels) != 1:
        raise ImportError('请先在当前 Python 环境安装原项目的 rust_hysbm 扩展。')
    runtime = output / '_runtime'
    with ZipFile(wheels[0]) as archive:
        for name in archive.namelist():
            if Path(name).parent == Path('rust_hysbm') and name.endswith(('.py', '.pyd')):
                archive.extract(name, runtime)
    sys.path.insert(0, str(runtime))


def build_parser():
    modes = '\n'.join(f'  {key:<12} {text}' for key, text in MODE_HELP.items())
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='实验模式（默认 w-share 和 w-differ）\n' + modes,
    )
    parser.add_argument('--school', nargs='+', choices=SCHOOLS, default=list(SCHOOLS))
    parser.add_argument('--task', choices=('cv', 'full', 'both'), default='both')
    parser.add_argument('--mode', '--modes', nargs='+', choices=MODES, metavar='MODE',
                        default=['w-share', 'w-differ'], help='可同时指定多种模式，说明见下方。')
    parser.add_argument('--order-sets', default='[[2,3,4,5]]', help='共同二阶预测用 [[2],[2,3,4,5]]')
    parser.add_argument('--seeds', nargs='+', type=int, default=[234, 235, 236])
    parser.add_argument('--folds', nargs='+', type=int, choices=range(5), default=list(range(5)))
    parser.add_argument('--train-rounds', '--train_rounds', type=int, help='默认沿用各任务的重启次数')
    parser.add_argument('--em-iter', '--em_iter', type=int, default=100, help='两校统一上限，0 沿用旧协议')
    parser.add_argument('--mp-iter', '--mp_iter', type=int, help='仅修改训练时的 BP 上限')
    parser.add_argument('--prior-floor', type=float, default=1e-4, help='只对 w-floor 生效')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    return parser


def prepare(args):
    if not set(args.mode).issubset(MODES):
        raise ValueError(f'可选模式 {MODES}')
    args.data_dir = args.data_dir.resolve()
    sizes = json.loads(args.order_sets)
    if not isinstance(sizes, list) or not sizes or any(
            not isinstance(ds, list) or not ds or any(type(d) is not int for d in ds)
            or 2 not in ds or not set(ds).issubset(ORDERS) or ds != sorted(set(ds)) for ds in sizes):
        raise ValueError('阶数集合须包含二阶，并从 2 到 5 升序选择。')
    args.order_sets = [tuple(ds) for ds in sizes]
    if any(len(set(a)) != len(a) for a in (args.order_sets, args.school, args.mode, args.folds, args.seeds)):
        raise ValueError('同一参数列表中不能重复。')
    if (args.em_iter < 0 or args.n_jobs < 1 or not 0 < args.prior_floor < 1
            or any(v is not None and v < 1 for v in (args.train_rounds, args.mp_iter))):
        raise ValueError('检查迭代次数、进程数、先验下限和重启次数。')
    tasks = []
    for school in args.school:
        archive, source, full = SCHOOLS[school]
        root = args.data_dir / archive
        manifest = read_json(root / 'cv5/split_manifest.json')
        cfg = manifest['configuration']
        if cfg['split_seed'] != 234 or cfg['orders'] != ORDERS or cfg['fold_count'] != 5:
            raise ValueError('需要原始的五折划分和种子。')
        if digest_file(args.data_dir / source) != cfg['source_sha256']:
            raise ValueError(f'源数据和归档不匹配 {source}')
        cv = read_json(root / 'protocol.json')['configuration']
        controls = {name: cv['final_bp_' + name.removeprefix('mp_')]
                    for name in ('mp_iter', 'mp_thresh', 'patience', 'seed')}
        folds = ([] if args.task == 'full' else args.folds) + ([] if args.task == 'cv' else [-1])
        for fold in folds:
            options = cv if fold >= 0 else read_json(args.data_dir / full / 'protocol.json')['configuration']
            if fold >= 0:
                for name in ('train.txt', 'validation.npz'):
                    rel = f'fold_{fold:02d}/{name}'
                    if digest_file(root / 'cv5' / rel) != manifest['files'][rel]:
                        raise ValueError(f'原始划分已变化 {rel}')
            settings = {key: options[key] for key in TRAIN}
            settings['em_iter'] = args.em_iter or settings['em_iter']
            settings['mp_iter'] = args.mp_iter or settings['mp_iter']
            rounds = args.train_rounds or options['train_rounds']
            if min(args.seeds) < 0 or max(args.seeds) + 1024 * (rounds - 1) >= 2**32:
                raise ValueError('初始化种子超出 uint32 范围。')
            for ds, seed, restart, mode in product(args.order_sets, args.seeds, range(rounds), args.mode):
                tasks.append(dict(school=school, fold=fold, seed=seed, restart=restart,
                                  init_seed=seed + 1024 * restart, mode=mode, K=options['K'],
                                  orders='-'.join(map(str, ds)), settings=settings, controls=controls,
                                  N=manifest['N'], prior_floor=args.prior_floor,
                                  data_dir=str(args.data_dir), output=str(args.output)))
    return tasks


@lru_cache(maxsize=2)
def training_graph(data_dir, school, fold, N, orders):
    from src.data.data_io import load_data
    from src.data.representation.incidence_hypergraph import IncidenceHypergraph

    archive, source, _ = SCHOOLS[school]
    if fold < 0:
        with np.load(Path(data_dir) / source, allow_pickle=True) as data:
            B = data['B']
            graph = IncidenceHypergraph(B if B.shape else B.item())
    else:
        path = Path(data_dir) / archive / f'cv5/fold_{fold:02d}/train.txt'
        graph = load_data(hye_file=str(path), N=N)
    graph = graph.hye_sizes_select(list(orders))
    if graph.N != N or set(graph.selected_hye_sizes) != set(orders):
        raise ValueError('所选超边阶数或节点数与原始数据不符。')
    return graph


@lru_cache(maxsize=2)
def evaluation(data_dir, school, fold):
    # Reserve all validation negatives. The training diagnostic uses its own RNG stream.
    root = Path(data_dir) / SCHOOLS[school][0] / 'cv5'
    splits = [load_validation(root / f'fold_{f:02d}/validation.npz', f, ORDERS) for f in range(5)]
    val = splits[fold]
    forbidden = set().union(*(v['positives'] | v['negatives'] for v in splits))
    path = root / f'fold_{fold:02d}/train.txt'
    edges = [tuple(sorted(map(int, line.split()))) for line in path.read_text().splitlines() if line.strip()]
    if set(edges) != set().union(*(v['positives'] for v in splits)) - val['positives']:
        raise ValueError('训练集和测试集不互补。')
    train = {'N': val['N'], 'by_order': {}}
    for d in ORDERS:
        pos = [e for e in edges if len(e) == d]
        rng = np.random.default_rng(np.random.SeedSequence([234, d, fold, 2]))
        neg = sample_negative_edges(val['N'], d, len(pos), forbidden, rng)
        train['by_order'][d] = dict(edges=np.array(pos + neg), labels=np.repeat([1, 0], len(pos)))
    two = val['by_order'][2]
    signature = hashlib.sha256(two['edges'].tobytes() + two['labels'].tobytes()).hexdigest()
    return train, val, signature


def map_nmi(path, q):
    with path.open(encoding='utf-8-sig') as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row['nodeID']))
    if [int(row['nodeID']) for row in rows] != list(range(len(q))):
        raise ValueError('元数据和图中的节点不匹配。')
    y = np.array([int(row['classID']) for row in rows])
    joint = np.zeros((y.max() + 1, q.shape[1]))
    np.add.at(joint, (y, q.argmax(axis=1)), 1.)
    joint /= joint.sum()

    def entropy(p):
        p = p[p > 0]
        return -np.sum(p * np.log(p))

    denom = entropy(joint.sum(axis=0)) + entropy(joint.sum(axis=1))
    return float(2 * (denom - entropy(joint)) / denom) if denom else 1.


def run_task(task):
    from src.model import dynamic_updates
    from src.model.loop_hypergraph_block_model_rust_revision import (
        InnerBPNotConverged, loop_HypergraphBlockModel
    )

    dynamic_updates.N_JOBS = 1
    if not hasattr(dynamic_updates.rust_hysbm, 'compute_psi_all_loop_p_data'):
        raise ImportError('当前环境没有可用的 rust_hysbm 扩展。')
    school, fold, seed = task['school'], task['fold'], task['seed']
    requested = tuple(map(int, task['orders'].split('-')))
    graph = training_graph(task['data_dir'], school, fold, task['N'], requested)
    orders = list(map(int, graph.selected_hye_sizes))
    key = f"{school}_{fold}_{seed}_{task['restart']}_{task['orders']}_{task['mode']}"
    path = Path(task['output']) / 'runs' / key
    settings = task['settings']
    row = {k: task[k] for k in ('school', 'fold', 'seed', 'restart', 'init_seed', 'mode', 'orders', 'N', 'K')}
    row.update(em_limit=settings['em_iter'], mp_limit=settings['mp_iter'])
    np.random.seed(seed)
    random.seed(seed)
    model = loop_HypergraphBlockModel(
        n=None, p_list=None, N=graph.N, K=task['K'], fix_hye_size=None,
        selected_hye_sizes=orders, shared_hye_sizes=[list(requested)],
        omega={d: 1. for d in orders}, affinity_update='paper-w', share_beta_d=False,
        mode=task['mode'], prior_floor=task['prior_floor']
    )
    # A single failed inner call excludes this start from every strict comparison.
    model.inner_check = (settings['mp_patience'], settings['mp_thresh'])
    try:
        model.em_inference(hypergraph=graph, seed=task['init_seed'], **settings)
    except (InnerBPNotConverged, ArithmeticError) as exc:
        inner = isinstance(exc, InnerBPNotConverged)
        row.update(status='inner_limit' if inner else 'numerical_error', error=str(exc),
                   init_id=model.init_id, em_iters=len(model.log_marginal_diff),
                   bp_steps=sum(map(len, model.log_marginal_diff)), inner_limit=int(inner),
                   em_ok=False)
        write_json(path.with_suffix('.json'), row)
        return row
    histories = model.log_marginal_diff
    patience = settings['mp_patience']
    inner_ok = [len(a) >= patience and np.all(np.asarray(a[-patience:]) <= settings['mp_thresh'])
                for a in histories]
    # 式 (A31)  Δ_EM = ‖n_new−n_old‖₁ + mean_d(‖c_new^(d)−c_old^(d)‖₁ / ‖c_old^(d)‖₁)。
    row.update(init_id=model.init_id, em_iters=len(histories), bp_steps=sum(map(len, histories)),
               em_ok=model.em_stop_reason == 'em_thresh',
               delta_em=float(model.n_diff[-1] + model.c_diff[-1]),
               inner_limit=sum(not ok for ok in inner_ok),
               max_scale_error=model.max_scale_error, max_p=float(model.p.max()))
    for i, d in enumerate(orders):
        # 式 (F1)  ĉ_d = d(d−1)m_d/N，c₀ = ĉ₂，β_d = ĉ_d/ĉ₂，s_d = ĉ_d/N。
        scale = d * (d - 1) * graph.hye_count[d] / graph.N**2
        if not np.isclose(model.layer_scale[d], scale, atol=0., rtol=1e-12):
            raise ArithmeticError('Layer scale differs from Eq. (F1).')
        row[f'beta_{d}'] = float(model.effective_beta_d[d])
        row[f'target_{d}'] = float(scale)
        row[f'realized_{d}'] = float(model.n @ model.p[i] @ model.n)

    if not all(inner_ok):
        row['status'] = 'inner_limit'
    elif not row['em_ok']:
        row['status'] = 'em_limit'
    else:
        # Original full BP, without dropout. _close also checks one extra full update.
        diag = _close(model, graph, task['controls'])
        row.update(status='ok' if diag['converged'] else 'final_bp',
                   bp_closure=diag['bp_iterations'], residual=diag['residual'])

    if row['status'] == 'ok':
        orders, n, p, q = _fitted_arrays(model, requested)
        row.update(nmi=map_nmi(Path(task['data_dir']) / f'{school}_school_meta.csv', q),
                   empty_map=int(np.sum(np.bincount(q.argmax(1), minlength=model.K) == 0)),
                   min_soft_occupancy=float(q.sum(axis=0).min()))
        if fold >= 0:
            train, val, row['val_id_2'] = evaluation(task['data_dir'], school, fold)
            with np.errstate(divide='ignore'):
                fit = dict(log_marginals=np.log(q), p=p)
            for name, sample in [('train', train), ('val', val)]:
                scores = score_fit(fit, sample, orders, requested)
                row[name + '_auc'] = scores['weighted_auc']
                for result in scores['per_order']:
                    row[f"{name}_auc_{result['order']}"] = result['auc']
            row['gap'] = row['train_auc'] - row['val_auc']
        np.savez_compressed(path.with_suffix('.npz'), orders=orders, n=n, p=p, q=q,
                            n_diff=model.n_diff, c_diff=model.c_diff)
    write_json(path.with_suffix('.json'), row)
    return row


def run(args):
    from datetime import datetime

    if args.output is None:
        args.output = DATA / 'CTP_revision/realdata' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    args.output = args.output.resolve()
    tasks = prepare(args)
    if not args.dry_run:
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError(f'为保留已有结果，请指定空目录 {args.output}')
        args.output.mkdir(parents=True, exist_ok=True)
        prepare_rust(args.output)
    print(f'{len(tasks)} fits, output = {args.output}', flush=True)
    if args.dry_run:
        for school in args.school:
            for kind in ('cv', 'full'):
                group = [t for t in tasks if t['school'] == school and (t['fold'] < 0) == (kind == 'full')]
                if group:
                    print(school, kind, len(group), group[0]['settings'], group[0]['controls'])
        return

    (args.output / 'runs').mkdir()
    write_json(args.output / 'tasks.json', tasks)
    records = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(args.n_jobs, len(tasks))) as pool:
        for row in pool.map(run_task, tasks):
            records.append(row)
            print(f"[{len(records)}/{len(tasks)}] {row['school']} fold={row['fold']} "
                  f"{row['init_seed']} {row['mode']} {row['status']}", flush=True)
    fields = list(dict.fromkeys(key for row in records for key in row))
    write_csv(args.output / 'runs.csv', fields, records)
    summarize(records, args.output)
    print(f'Elapsed time {time.perf_counter() - started:.2f} s')


# Paired statistics shared by the training driver and realdata_plot.ipynb.
LABELS = ['school', 'task', 'subset', 'left_mode', 'left_orders',
          'right_mode', 'right_orders', 'metric']
VALUES = ['left', 'right', 'delta']


def grouped(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in fields)].append(row)
    return sorted(groups.items())


def comparisons(columns, task):
    # Match each pair independently of failures in other modes.
    for orders in sorted({orders for orders, mode in columns}):
        modes = sorted(m for d, m in columns if d == orders)
        if 'w-no-finite' in modes and 'w-original' in modes:
            yield 'cap', [(orders, 'w-no-finite'), (orders, 'w-original')]
        if 'w-share' not in modes:
            continue
        for mode in modes:
            if mode != 'w-share':
                yield 'pair', [(orders, 'w-share'), (orders, mode)]
    if task == 'cv':
        for orders, mode in sorted(columns):
            if orders == '2-3-4-5' and ('2', mode) in columns:
                yield 'common_2', [(orders, mode), ('2', mode)]


def matched(columns, required, subset):
    starts = set.intersection(*(set(columns[key]) for key in required))
    pairs = []
    for start in sorted(starts):
        fits = [columns[key][start] for key in required]
        if any(row['status'] != 'ok' for row in fits):
            continue
        if len({int(row['init_seed']) for row in fits}) != 1:
            raise ValueError(f'初始化种子不一致 {required} {start}')
        if subset == 'common_2':
            ids = {row.get('val_id_2') for row in fits}
            if len(ids) != 1 or not all(ids):
                raise ValueError(f'二阶留出样本不一致或缺失 {required} {start}')
        else:
            ids = {row.get('init_id') for row in fits}
            if len(ids) != 1 or not all(ids):
                raise ValueError(f'初始化状态不一致或缺失 {required} {start}')
        pairs.append(fits)
    return len(starts), pairs


def average(rows):
    return {key: fmean(row[key] for row in rows) for key in VALUES}


def aggregate(pairs, task):
    units = []
    for (unit,), rows in grouped(pairs, 'fold' if task == 'cv' else 'seed'):
        seeds = [average(group) for _, group in grouped(rows, 'seed')]
        units.append(dict(unit=unit, n_pairs=len(rows), n_seeds=len(seeds), **average(seeds)))
    return units


def statistics(units, task):
    from scipy.special import stdtrit

    # Corrected five-fold approximation. Incomplete CV has no interval.
    n = len(units)
    if task == 'cv' and n == 5:
        interval, factor = 'corrected_cv95', stdtrit(4, .975) * math.sqrt(1 / 5 + 1 / 4)
    elif task == 'full' and n >= 2:
        interval, factor = 'seed_t95', stdtrit(n - 1, .975) / math.sqrt(n)
    else:
        interval, factor = '', None
    result = dict(n_units=n, interval=interval)
    for key in VALUES:
        values = [row[key] for row in units]
        mean = fmean(values) if n else ''
        sd = stdev(values) if n > 1 else ''
        result[key + '_mean'] = mean
        result[key + '_sd'] = sd
        result[key + '_low'] = mean - factor * sd if factor is not None else ''
        result[key + '_high'] = mean + factor * sd if factor is not None else ''
    return result


def paired_tables(records):
    """Return each table as (columns, rows) without writing any files.

    Match converged restarts within a fold and seed. For CV, average restarts
    within each seed, then seeds within each fold. For full-data NMI, use
    seeds as the independent units on the same graph. Deltas are left minus right.
    """
    data = []
    for row in records:
        if row['mode'] not in MODES:
            raise ValueError(f"不支持的实验模式 {row['mode']}，请先筛选需要汇总的记录。")
        fold = int(row['fold'])
        if fold not in range(-1, 5):
            raise ValueError(f'fold 超出范围 {fold}')
        data.append(dict(row, fold=fold, seed=int(row['seed']), restart=int(row['restart']),
                         task='full' if fold == -1 else 'cv'))
    failures = sorted({row['status'] for row in data} - {'ok'})
    convergence, scores, by_unit, summary = [], [], [], []
    for (school, task), rows in grouped(data, 'school', 'task'):
        columns = {}
        for (orders, mode), group in grouped(rows, 'orders', 'mode'):
            starts = {(r['fold'], r['seed'], r['restart']): r for r in group}
            if len(starts) != len(group):
                raise ValueError(f'重复运行记录 {school} {task} {orders} {mode}')
            columns[orders, mode] = starts
            count = Counter(r['status'] for r in group)
            convergence.append(dict(school=school, task=task, orders=orders, mode=mode,
                                    n_starts=len(group), n_ok=count['ok'],
                                    n_failed=len(group) - count['ok'], **{
                                        'status_' + name: count[name] for name in failures}))

        for subset, required in comparisons(columns, task):
            n_matched, pairs = matched(columns, required, subset)
            orders = required[0][0].split('-')
            metrics = ['val_auc', *['val_auc_' + d for d in orders]]
            if task == 'full':
                metrics = ['nmi']
            elif subset == 'common_2':
                metrics = ['val_auc_2']
            elif pairs and all(r.get('train_auc') not in ('', None) for fits in pairs for r in fits):
                metrics.append('train_auc')
            for metric in metrics:
                label = dict(school=school, task=task, subset=subset, metric=metric,
                             left_orders=required[0][0], left_mode=required[0][1],
                             right_orders=required[1][0], right_mode=required[1][1])
                current = []
                for row, other in pairs:
                    left, right = float(row[metric]), float(other[metric])
                    if not all(-1e-12 <= v <= 1 + 1e-12 for v in (left, right)):
                        raise ValueError(f'无效分数 {label}')
                    current.append(dict(**label, fold=row['fold'], seed=row['seed'],
                                        restart=row['restart'], init_seed=row['init_seed'],
                                        left=left, right=right, delta=left - right))
                units = aggregate(current, task)
                scores.extend(current)
                by_unit.extend(dict(**label, **r) for r in units)
                summary.append(dict(**label, n_matched=n_matched, n_pairs=len(current),
                                    n_folds=len(units) if task == 'cv' else 0,
                                    **statistics(units, task)))

    fields = ['school', 'task', 'orders', 'mode', 'n_starts', 'n_ok', 'n_failed']
    return {
        'convergence': (fields + ['status_' + name for name in failures], convergence),
        'paired_scores': (LABELS + ['fold', 'seed', 'restart', 'init_seed'] + VALUES, scores),
        'paired_units': (LABELS + ['unit', 'n_pairs', 'n_seeds'] + VALUES, by_unit),
        'paired_summary': (LABELS + ['n_matched', 'n_pairs', 'n_folds',
                                     *statistics([], 'cv')], summary),
    }


def write_paired_tables(tables, output):
    """Write the four CSV files using the original columns and row order."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, (columns, rows) in tables.items():
        write_csv(output / f'{name}.csv', columns, rows)


def summarize(records, output):
    """Keep the training and command-line summaries identical to the notebook tables."""
    tables = paired_tables(records)
    write_paired_tables(tables, output)
    return tables['paired_summary'][1]


# Original training-only comparison (--legacy).
LEGACY_MODES = {
    'w-differ': ('paper-w', 'differ'),
    'w-share': ('paper-w', 'share'),
    'p-differ': ('direct-p', 'differ'),
    'p-share': ('direct-p', 'share'),
}
DEFAULT_TRAIN_LIST = [f'high_school_train{i}' for i in (1, 2, 3, 4, 0)]
DEFAULT_ORDER_SETS = [[2], [2, 3], [2, 4], [2, 5], [2, 3, 4],
                      [2, 3, 5], [2, 4, 5], [2, 3, 4, 5]]
SCALAR_KEYS = ['overlap', 'overlap_active', 'best_free_energy', 'em_total_time',
               'update_message_ratio', 'update_vertex_ratio']
DIAGNOSTIC_KEYS = ['all_free_energy', 'n_diff', 'c_diff', 'log_marginal_diff',
                   'mp_iter_per_em_iter', 'em_time_per_iter']
TRAIN_PARAMETERS = ['em_iter', 'em_thresh', 'mp_iter', 'mp_thresh', 'mp_patience',
                    'train_rounds', 'dropout', 'dropout_vertex', 'dropout_vertex_FVS',
                    'dropout_vertex_rest', 'dropout_FVS']


def object_array(values):
    values = list(values)
    result = np.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        result[i] = value
    return result


def scalar_from_npz(data, key):
    if key not in data.files:
        return float('nan')
    value = np.asarray(data[key], dtype=object).reshape(-1)
    if not len(value) or value[0] is None:
        return float('nan')
    try:
        return float(value[0])
    except (TypeError, ValueError):
        return float('nan')


def canonical_groups(groups):
    return tuple(sorted(tuple(sorted(map(int, group))) for group in groups))


def legacy_build_parser():
    parser = argparse.ArgumentParser(
        prog=Path(__file__).name + ' --legacy', allow_abbrev=False,
        description='Compare original W/p fits using training diagnostics only. '
                    'Use --node-assignments to compute overlap.',
    )
    parser.add_argument('--project-dir', type=Path, default=PROJECT_DIR)
    parser.add_argument('--entrypoint', help='Training script relative to --project-dir')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--model', type=str.lower, choices=('hsbm', 'dchsbm'),
                        default='hsbm', help='模型：HSBM（默认）或DCHSBM；大小写均可')
    parser.add_argument('--mode', '--modes', nargs='+', choices=['all', *LEGACY_MODES],
                        default=['all'], help='all=HSBM四组/DCHSBM两组W；也可指定一组或多组')
    parser.add_argument('--train-list', nargs='+', default=DEFAULT_TRAIN_LIST)
    parser.add_argument('--order-sets', default=json.dumps(DEFAULT_ORDER_SETS),
                        help='JSON，例如 [[2,3],[2,3,4,5]]')
    parser.add_argument('--seeds', nargs='+', type=int, default=[234])
    parser.add_argument('--K', type=int, default=10)
    parser.add_argument('--n-jobs', type=int, default=40,
                        help='全局训练进程上限；-1使用90%%逻辑CPU预算')
    parser.add_argument('--inner-jobs', type=int,
                        help='每个训练的n_jobs/Rayon线程；省略时按CPU预算自动分配')
    parser.add_argument('--node-assignments', type=Path,
                        help='可选真实节点标签，仅传给原入口用于计算Overlap')
    parser.add_argument('--dry-run', action='store_true')
    for name, default, kind in [('em_iter', 20, int), ('em_thresh', 1e-5, float),
                              ('mp_iter', 2000, int), ('mp_thresh', 1e-5, float),
                              ('mp_patience', 50, int), ('train_rounds', 10, int),
                              ('dropout', 0., float), ('dropout_vertex', 0., float),
                              ('dropout_vertex_FVS', .8, float),
                              ('dropout_vertex_rest', .8, float), ('dropout_FVS', 0., float)]:
        parser.add_argument('--' + name.replace('_', '-'), '--' + name,
                            dest=name, type=kind, default=default)
    return parser


def validate(args):
    if 'all' in args.mode:
        if args.mode != ['all']:
            raise ValueError('--mode all不能再和其他模式同时指定')
        args.mode = [name for name in LEGACY_MODES
                     if args.model == 'hsbm' or LEGACY_MODES[name][0] == 'paper-w']
    elif len(set(args.mode)) != len(args.mode):
        raise ValueError('模式不能重复')
    if args.model == 'dchsbm':
        unsupported = [name for name in args.mode if LEGACY_MODES[name][0] != 'paper-w']
        if unsupported:
            raise ValueError('DCHSBM目前只支持W更新，不能使用' + ', '.join(unsupported)
                             + '；请使用--mode w-differ、w-share或all')
    # Use a fixed ordering so argument order does not change task IDs or result paths.
    args.mode = [name for name in LEGACY_MODES if name in args.mode]
    if not args.train_list or len(set(args.train_list)) != len(args.train_list):
        raise ValueError('训练集列表不能为空或重复')
    for name in args.train_list:
        if not name or not name.replace('_', '').replace('-', '').isalnum():
            raise ValueError(f'训练集须为注册名称，不含路径或后缀：{name!r}')
    try:
        sets = json.loads(args.order_sets)
    except (ValueError, TypeError) as error:
        raise ValueError('--order-sets须为JSON二维整数列表') from error
    if not isinstance(sets, list) or not sets:
        raise ValueError('--order-sets须为非空二维整数列表')
    for sizes in sets:
        if (not isinstance(sizes, list) or not sizes
                or any(isinstance(d, bool) or not isinstance(d, int) or d < 2 for d in sizes)
                or len(set(sizes)) != len(sizes)):
            raise ValueError('每个阶数组合须包含不同的整数阶数>=2')
    args.order_sets = [sorted(sizes) for sizes in sets]
    if len({tuple(s) for s in args.order_sets}) != len(args.order_sets):
        raise ValueError('阶数组合不能重复')
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('种子不能为空或重复')
    if any(seed < 0 or seed + (args.train_rounds - 1) * 1024 >= 2**32 for seed in args.seeds):
        raise ValueError('种子及各重启的种子须在uint32范围内')
    if args.K < 2 or args.n_jobs == 0 or args.n_jobs < -1:
        raise ValueError('K须>=2；n-jobs须为正整数或-1')
    if args.inner_jobs is not None and args.inner_jobs < 1:
        raise ValueError('inner-jobs须为正整数')
    for key in ('em_iter', 'mp_iter', 'mp_patience', 'train_rounds'):
        if getattr(args, key) < 1:
            raise ValueError(f'{key}须为正整数')
    for key in ('em_thresh', 'mp_thresh'):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key}须为有限正数')
    for key in ('dropout', 'dropout_vertex', 'dropout_vertex_FVS', 'dropout_vertex_rest', 'dropout_FVS'):
        value = getattr(args, key)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{key}须在[0,1]内')


def legacy_prepare(args):
    validate(args)
    project = args.project_dir.resolve()
    entry = Path(args.entrypoint or 'main_message_passing_loop_new.py')
    if args.entrypoint is None and not (project / entry).is_file():
        entry = Path('main_message_passing_loop.py')
    if not entry.is_absolute():
        entry = project / entry
    entry = entry.resolve()
    inputs = {name: project / 'data/processed_input' / f'{name}.npz'
              for name in args.train_list}
    required = [entry, *inputs.values()]
    if args.node_assignments is not None:
        args.node_assignments = args.node_assignments.resolve()
        required.append(args.node_assignments)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError('尚未启动训练，以下文件不存在：\n' + '\n'.join(missing))
    source = entry.read_text(encoding='utf-8-sig')
    for flags in [('--affinity-update', '--affinity_update'), ('--shared_hye_sizes',), ('--model',)]:
        if not any(flag in source for flag in flags):
            raise ValueError(f'训练入口不支持{flags[0]}，请使用配套新版入口：{entry}')
    count = len(args.mode) * len(args.order_sets) * len(args.train_list) * len(args.seeds)
    cpu_budget = max(1, int((os.cpu_count() or 1) * .9))
    if args.inner_jobs is not None and args.inner_jobs > cpu_budget:
        raise ValueError(f'inner-jobs={args.inner_jobs}超过整机CPU预算{cpu_budget}')
    outer = min(cpu_budget if args.n_jobs == -1 else args.n_jobs, count, cpu_budget)
    inner = args.inner_jobs or max(1, cpu_budget // outer)
    if outer * inner > cpu_budget:
        outer = max(1, min(outer, cpu_budget // inner))
    configuration = {key: getattr(args, key) for key in TRAIN_PARAMETERS}
    configuration.update(K=args.K, modes=args.mode, order_sets=args.order_sets,
                         train_list=args.train_list, seeds=args.seeds,
                         inner_jobs=inner, model=args.model,
                         node_assignments=str(args.node_assignments) if args.node_assignments else None)
    hashes = {str(path): digest_file(path) for path in required}
    sources = {str(entry): hashes[str(entry)], 'comparison_runner': digest_file(__file__)}
    for path in sorted((project / 'src').rglob('*.py')):
        sources[str(path.relative_to(project))] = digest_file(path)
    protocol = dict(configuration=configuration, inputs=hashes, sources=sources,
                    numpy_version=np.__version__, metric_scope='original training metrics; no AUC computed')
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True,
                                            ensure_ascii=False).encode()).hexdigest()
    output = (args.output or project / 'data/synthetic_m_realdata/W_compare').resolve()
    root = output / f'run_{fingerprint[:12]}'
    root.mkdir(parents=True, exist_ok=True)
    old = root / 'protocol.json'
    if old.is_file() and json.loads(old.read_text(encoding='utf-8')) != protocol:
        raise ValueError(f'输出协议冲突，请换--output目录：{root}')
    write_json(old, protocol)
    return project, entry, inputs, root, fingerprint, outer, inner


def prepare_tasks(args, project, entry, inputs, root, fingerprint, inner):
    tasks = []
    for mode in args.mode:
        affinity, sharing = LEGACY_MODES[mode]
        for idx_sizes, sizes in enumerate(args.order_sets):
            for idx_train, dataset in enumerate(args.train_list):
                for seed in args.seeds:
                    idx = len(tasks)
                    directory = (root / mode / dataset /
                                 f'case_{idx_sizes:03d}_sizes_{"_".join(map(str, sizes))}' /
                                 f'seed_{seed}')
                    directory.mkdir(parents=True, exist_ok=True)
                    sizes_file = directory / 'selected_hye_sizes.txt'
                    np.savetxt(sizes_file, sizes, fmt='%d')
                    groups = shared_groups(sizes, sharing)
                    groups_file = directory / 'shared_hye_sizes.json'
                    write_json(groups_file, groups)
                    mp_dir = directory / 'mp_results'
                    mp_dir.mkdir(exist_ok=True)
                    command = [sys.executable, str(entry), '--model', args.model,
                               '--affinity-update', affinity, '--real_dataset', dataset,
                               '--selected_hye_sizes', str(sizes_file),
                               '--shared_hye_sizes', str(groups_file), '--save_dir', str(mp_dir),
                               '--K', str(args.K), '--seed', str(seed), '--n_jobs', str(inner)]
                    for key in TRAIN_PARAMETERS:
                        command += ['--' + key, str(getattr(args, key))]
                    if args.node_assignments is not None:
                        command += ['--node_assignments', str(args.node_assignments)]
                    task = dict(idx=idx, idx_train=idx_train, idx_sizes=idx_sizes,
                                model=args.model, mode=mode, affinity_update=affinity, sharing=sharing,
                                seed=seed, selected_hye_sizes=sizes, shared_hye_sizes=groups,
                                real_dataset=dataset, dataset=dataset, train_file=str(inputs[dataset]),
                                directory=str(directory), inferred_params_path=str(mp_dir / 'inferred_params.npz'),
                                command=command, fingerprint=fingerprint, K=args.K)
                    write_json(directory / 'task.json', task)
                    tasks.append(task)
    return tasks


def read_result(task):
    path = Path(task['inferred_params_path'])
    with np.load(path, allow_pickle=True) as data:
        if ('model' not in data.files
                or str(np.asarray(data['model']).item()).lower() != task['model']):
            raise ValueError(f'训练结果中的模型不符（要求{task["model"]}）：{path}')
        if ('affinity_update' not in data.files
                or str(np.asarray(data['affinity_update']).item()) != task['affinity_update']):
            raise ValueError(f'训练结果未确认请求的更新模式：{path}')
        if ('shared_hye_sizes' not in data.files
                or canonical_groups(np.asarray(data['shared_hye_sizes'], dtype=object).tolist())
                != canonical_groups(task['shared_hye_sizes'])):
            raise ValueError(f'训练结果中的分组不符：{path}')
        selected = np.asarray(data['selected_hye_sizes'], dtype=int).ravel().tolist()
        if set(selected) != set(task['selected_hye_sizes']) or len(selected) != len(set(selected)):
            raise ValueError(f'训练结果中的阶数不符，检查是否有空阶层：{path}')
        p, n = np.asarray(data['p']), np.asarray(data['n']).reshape(-1)
        if p.shape != (len(selected), task['K'], task['K']) or n.shape != (task['K'],):
            raise ValueError(f'训练结果的p/n形状不符：{path}')
        if task['mode'] == 'p-share' and not all(np.allclose(matrix, p[0]) for matrix in p):
            raise ValueError(f'p-share结果中的完整p不相同：{path}')
        result = {key: value for key, value in task.items() if key != 'command'}
        result.update(p=p, n=n, log_marginals=np.asarray(data['log_marginals']))
        for key in SCALAR_KEYS:
            result[key] = scalar_from_npz(data, key)
        for key in DIAGNOSTIC_KEYS:
            result[key] = np.asarray(data[key]) if key in data.files else None
    return result


def legacy_run_task(task, project, inner):
    directory = Path(task['directory'])
    completion = directory / 'complete.json'
    path = Path(task['inferred_params_path'])
    if completion.is_file():
        saved = json.loads(completion.read_text(encoding='utf-8'))
        if (saved['fingerprint'] != task['fingerprint'] or not path.is_file()
                or saved['inferred_params_sha256'] != digest_file(path)):
            raise ValueError(f'已有结果的缓存记录不一致：{directory}')
        result = read_result(task)
        result.update(cached=True, wall_seconds=saved['wall_seconds'])
        print(f'[cache] {task["model"].upper()} {task["mode"]} {task["dataset"]} D={task["selected_hye_sizes"]} seed={task["seed"]}', flush=True)
        return result
    env = os.environ.copy()
    env.update(PYTHONIOENCODING='utf-8', PYTHONHASHSEED=str(task['seed']),
               RAYON_NUM_THREADS=str(inner))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'
    prefix = f'{task["model"].upper()} {task["mode"]} {task["dataset"]} D={task["selected_hye_sizes"]} seed={task["seed"]}'
    print(f'[start {task["idx"]}] {prefix}', flush=True)
    started = time.perf_counter()
    log_file = directory / 'mp_results/run_log.txt'
    # Outputs without a complete marker are incomplete; remove stale final NPZ before retrying the entry point.
    if path.is_file():
        path.unlink()
    with log_file.open('w', encoding='utf-8') as stream:
        process = subprocess.Popen(task['command'], cwd=project, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace', bufsize=1)
        try:
            for number, line in enumerate(process.stdout, 1):
                stream.write(line)
                if number <= 20 or number % 50 == 0:
                    print(f'[{prefix}] {line}', end='', flush=True)
            process.wait()
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
                process.wait()
    if process.returncode:
        tail = '\n'.join(log_file.read_text(encoding='utf-8', errors='replace').splitlines()[-50:])
        raise RuntimeError(f'训练失败：{prefix}\n日志：{log_file}\n{tail}')
    result = read_result(task)
    seconds = time.perf_counter() - started
    write_json(completion, dict(fingerprint=task['fingerprint'], wall_seconds=seconds,
                               inferred_params_sha256=digest_file(path)))
    result.update(cached=False, wall_seconds=seconds)
    print(f'[done] {prefix}; overlap={result["overlap"]:.6f}; F={result["best_free_energy"]:.6f}', flush=True)
    return result


def write_summary(root, args, records, outer, inner):
    directory = root / 'summary'
    directory.mkdir(exist_ok=True)
    records = sorted(records, key=lambda row: row['idx'])
    summary = {key: np.array([row[key] for row in records], dtype=float) for key in SCALAR_KEYS}
    summary.update(n=np.stack([row['n'] for row in records]),
                   selected_hye_sizes_list=object_array(row['selected_hye_sizes'] for row in records),
                   p_list=object_array(row['p'] for row in records),
                   log_marginals_list=object_array(row['log_marginals'] for row in records),
                   case_results=object_array(records), train_list=np.array(args.train_list),
                   seeds=np.array(args.seeds), mode_list=np.array(args.mode),
                   K=np.asarray(args.K), outer_n_jobs=np.asarray(outer), inner_n_jobs=np.asarray(inner),
                   train_rounds=np.asarray(args.train_rounds))
    for key in DIAGNOSTIC_KEYS:
        summary[key + '_list'] = object_array(row[key] for row in records)
    for destination, key in [('model', 'model'), ('real_dataset', 'dataset'), ('train_file', 'train_file'),
                             ('inferred_params_paths', 'inferred_params_path'), ('mode', 'mode'),
                             ('affinity_update', 'affinity_update'), ('sharing', 'sharing'),
                             ('seed', 'seed'), ('task_indices', 'idx'), ('train_indices', 'idx_train'),
                             ('size_indices', 'idx_sizes'), ('wall_seconds', 'wall_seconds')]:
        summary[destination] = np.asarray([row[key] for row in records])
    for key in TRAIN_PARAMETERS:
        summary[key] = np.asarray(getattr(args, key))
    summary['seed_mp'] = np.asarray(args.seeds[0] if len(args.seeds) == 1 else args.seeds)
    temporary = directory / 'summary.npz.tmp'
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **summary)
    os.replace(temporary, directory / 'summary.npz')
    fields = ['model', 'mode', 'affinity_update', 'sharing', 'dataset', 'seed', 'selected_hye_sizes',
              *SCALAR_KEYS, 'wall_seconds', 'cached', 'inferred_params_path']
    rows = []
    for result in records:
        row = {key: result[key] for key in fields}
        row['selected_hye_sizes'] = json.dumps(row['selected_hye_sizes'])
        rows.append(row)
    write_csv(directory / 'summary.csv', fields, rows)
    paired = {}
    for result in records:
        key = (result['idx_sizes'], result['idx_train'], result['seed'])
        paired.setdefault(key, {})[result['mode']] = result
    fields = ['model', 'dataset', 'seed', 'selected_hye_sizes']
    for metric in SCALAR_KEYS:
        fields += [f'{metric}_{mode.replace("-", "_")}' for mode in LEGACY_MODES]
        fields += [f'delta_{metric}_w_minus_p_differ', f'delta_{metric}_w_minus_p_share',
                   f'delta_{metric}_share_minus_differ_w', f'delta_{metric}_share_minus_differ_p']
    rows = []
    for key in sorted(paired):
        group = paired[key]
        sample = next(iter(group.values()))
        row = dict(model=sample['model'], dataset=sample['dataset'], seed=sample['seed'],
                   selected_hye_sizes=json.dumps(sample['selected_hye_sizes']))
        for metric in SCALAR_KEYS:
            values = {mode: group.get(mode, {}).get(metric, float('nan')) for mode in LEGACY_MODES}
            for mode, value in values.items():
                row[f'{metric}_{mode.replace("-", "_")}'] = value
            row[f'delta_{metric}_w_minus_p_differ'] = values['w-differ'] - values['p-differ']
            row[f'delta_{metric}_w_minus_p_share'] = values['w-share'] - values['p-share']
            row[f'delta_{metric}_share_minus_differ_w'] = values['w-share'] - values['w-differ']
            row[f'delta_{metric}_share_minus_differ_p'] = values['p-share'] - values['p-differ']
        rows.append(row)
    write_csv(directory / 'comparison.csv', fields, rows)
    return directory


def legacy_run(args):
    project, entry, inputs, root, fingerprint, outer, inner = legacy_prepare(args)
    tasks = prepare_tasks(args, project, entry, inputs, root, fingerprint, inner)
    plan = dict(run_dir=str(root), entrypoint=str(entry), model=args.model, modes=args.mode,
                num_tasks=len(tasks), num_training_restarts=len(tasks) * args.train_rounds,
                outer_n_jobs=outer, inner_n_jobs=inner, tasks=tasks)
    write_json(root / 'plan.json', plan)
    print(f'模型：{args.model.upper()}\n模式：{args.mode}\n任务：{len(tasks)}；每任务重启：{args.train_rounds}\n'
          f'全局并行：{outer}；每任务n_jobs/Rayon：{inner}；BLAS/OMP：1\n'
          f'实验目录：{root}\n任务计划：{root / "plan.json"}', flush=True)
    if args.dry_run:
        print('Dry run complete; no training subprocess started.', flush=True)
        return
    records, failures = [], []
    with ThreadPoolExecutor(max_workers=outer) as pool:
        futures = {pool.submit(legacy_run_task, task, project, inner): task for task in tasks}
        for future in as_completed(futures):
            try:
                records.append(future.result())
            except Exception as error:
                failures.append(dict(task=futures[future], error=type(error).__name__, message=str(error)))
                print(f'ERROR: {error}', file=sys.stderr, flush=True)
    if records:
        directory = write_summary(root, args, records, outer, inner)
        print(f'汇总：{directory / "summary.npz"}\n逐任务表：{directory / "summary.csv"}\n'
              f'配对对照表：{directory / "comparison.csv"}', flush=True)
    write_json(root / 'status.json', dict(model=args.model, expected=len(tasks), completed=len(records),
                                         failed=len(failures), complete=not failures, failures=failures))
    if failures:
        raise RuntimeError(f'{len(failures)}个任务失败；已保存成功部分，详情见{root / "status.json"}')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['--summarize']:
        parser = argparse.ArgumentParser(
            description='Rebuild four paired CSV tables beside an existing runs.csv without fitting.'
        )
        parser.add_argument('--summarize', type=Path, required=True, metavar='RUNS_CSV')
        path = parser.parse_args(argv).summarize
        with path.open(encoding='utf-8-sig', newline='') as stream:
            summarize(csv.DictReader(stream), path.parent)
        print(f'Paired summaries saved in {path.parent.resolve()}')
        return 0
    if argv[:1] == ['--legacy']:
        args = legacy_build_parser().parse_args(argv[1:])
        try:
            legacy_run(args)
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            print(f'ERROR: {error}', file=sys.stderr)
            return 1
    else:
        run(build_parser().parse_args(argv))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
