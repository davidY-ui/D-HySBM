#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Table IV on archived folds with parallel seed evaluation.

Run the full seed range, then select jointly converged starts in seed order.
Save one NPZ per school. Use --legacy as the first argument for the original
early-stopping search with CSV reports.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
from statistics import fmean, stdev
import sys

# The comparison driver sets BLAS, OpenMP and Rayon thread counts before NumPy loads.
import D_realdata_W_compare as bp
import numpy as np

ROOT = Path(__file__).resolve().parent
ORDERS = [[2], [2,3], [2,4], [2,5], [2,3,4], [2,3,5], [2,4,5], [2,3,4,5]]
MODES = ('w-share', 'w-differ')
FIRST, TARGET, LIMIT = 237, 10, 1000
METRICS = ['AUC2', 'AUC3', 'AUC4', 'AUC5', 'AUCw']


# Number of nodes, number of fitted communities, metadata classes, BP limit, edge counts.
CONFIG = {
    'high': (327, 9, 9, 2000, [5498,2091,222,7]),
    'primary': (242, 10, 11, 1500, [7748,4600,347,9])
}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--school', choices=['high', 'primary', 'both'], default='both')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data/processed_input_1')
    parser.add_argument('--output', type=Path, default=ROOT/'table_iv_multiseed_output')
    parser.add_argument('--seed-start', '--seed_start', type=int, default=FIRST)
    parser.add_argument('--n-seeds', '--n_seeds', type=int, default=100,
                        help='每个阶集合、每折实际尝试的种子数，达到筛选目标也不提前停止')
    parser.add_argument('--keep', type=int, default=TARGET,
                        help='在全部尝试后按种子升序选取前几对，0 表示全部共同收敛')
    parser.add_argument('--n-jobs', '--n_jobs', type=int, default=5)
    parser.add_argument('--orders', nargs='+', default=['2','3','4','5'],
                        help='候选阶数池，默认 2 3 4 5；生成所有含二阶的组合')
    parser.add_argument('--order-sets', '--order_sets', nargs='*',
                        help="只跑指定集合，例如 '[2,3]' '[2,4,5]' 或 '[[2,3],[2,4,5]]'")
    parser.add_argument('--folds', nargs='+', type=int, choices=range(5), default=list(range(5)))
    parser.add_argument('--K', '--k', type=int, help='默认高中 9、小学 10；显式指定对选中的学校均生效')
    parser.add_argument('--train-rounds', '--train_rounds', type=int, default=1,
                        help='每个基础种子下的重复初始化次数')
    parser.add_argument('--restart-stride', type=int, default=1024)
    parser.add_argument('--em-iter', '--em_iter', type=int, default=100)
    parser.add_argument('--em-thresh', '--em_thresh', type=float, default=1e-5)
    parser.add_argument('--mp-iter', '--mp_iter', type=int, help='默认高中 2000，小学 1500')
    parser.add_argument('--mp-thresh', '--mp_thresh', type=float, default=1e-5)
    parser.add_argument('--mp-patience', '--mp_patience', type=int, default=50)
    parser.add_argument('--final-bp-iter', type=int, default=2000)
    parser.add_argument('--final-bp-thresh', type=float, default=1e-7)
    parser.add_argument('--final-bp-patience', type=int, default=10)
    parser.add_argument('--final-bp-seed', type=int, default=567)
    parser.add_argument('--dry-run', action='store_true')
    return parser


def parse_orders(orders, order_sets):
    # 命令行既可写 '[2,3]' '[2,4,5]'，也可写 '[[2,3],[2,4,5]]'。
    if any('[' in value for value in orders):
        if order_sets:
            raise ValueError('请用 --orders 指定阶数池，--order-sets 指定具体组合')
        order_sets, orders = orders, ['2','3','4','5']
    pool = [int(x) for item in orders for x in item.split(',')]
    if (len(pool)!=len(set(pool)) or 2 not in pool or not set(pool)<=set(bp.ORDERS)):
        raise ValueError('--orders 须包含归一化基准 2，阶数限 2、3、4、5 且不可重复')
    if not order_sets or order_sets==['all']:
        return [ds for ds in ORDERS if set(ds)<=set(pool)]
    raw = ' '.join(order_sets).strip()
    if '[' in raw:
        raw = re.sub(r',\s*\]', ']', raw)
        raw = re.sub(r'\]\s*\[', '],[', raw)
        if not re.match(r'^\[\s*\[', raw):
            raw = '['+raw+']'
        values = json.loads(raw)
    else:
        values = [[int(d) for d in item.split(',')] for item in order_sets]
    result = []
    for ds in values:
        if (not isinstance(ds,list) or not all(type(d) is int for d in ds)
                or 2 not in ds or len(set(ds))!=len(ds) or not set(ds)<=set(pool)):
            raise ValueError('每个组合须含 2，各阶不能重复或超出 --orders 范围')
        ds = sorted(ds)
        if ds in result:
            raise ValueError(f'组合重复 {ds}')
        result.append(ds)
    if not result:
        raise ValueError('至少需要一个阶集合')
    return result


def prepare(output, data, school='high'):
    N, K, _, limit, _ = CONFIG[school]
    args = bp.build_parser().parse_args([
        '--school', school, '--task', 'cv', '--mode', *MODES,
        '--order-sets', json.dumps(ORDERS), '--seeds', str(FIRST),
        '--train-rounds', '1', '--em-iter', '100', '--mp-iter', str(limit),
        '--output', str(output), '--data-dir', str(data)])
    groups = defaultdict(list)
    for task in bp.prepare(args):
        task['K'] = K
        if task['N'] != N:
            raise ValueError('Unexpected number of nodes')
        groups[task['orders'], task['fold']].append(task)
    if len(groups) != 40 or any(tuple(t['mode'] for t in ts) != MODES for ts in groups.values()):
        raise ValueError('Expected 8 sets x 5 folds x 2 models')
    return list(groups.values())


def graph_edges(g):
    edges = {tuple(sorted(map(int, e))) for e in g}
    if len(edges) != g.E:
        raise ValueError('Repeated hyperedges in the graph')
    return edges


def check_inputs(groups, data):
    school = groups[0][0]['school']
    N, _, classes, _, totals = CONFIG[school]
    K = groups[0][0]["K"]
    with (data/f'{school}_school_meta.csv').open(encoding='utf-8-sig') as stream:
        meta = list(csv.DictReader(stream))
    if sorted(int(r['nodeID']) for r in meta) != list(range(N)) or len({int(r['classID']) for r in meta}) != classes:
        raise ValueError(f'{school} metadata mismatch')
    original = graph_edges(bp.training_graph(str(data), school, -1, N, tuple(bp.ORDERS)))
    if [sum(len(e)==d for e in original) for d in bp.ORDERS] != totals:
        raise ValueError('Source counts differ from the archived study')
    ids, by_fold, covered, audit = {}, {}, set(), []
    for f in range(5):
        _, val, ids[f] = bp.evaluation(str(data), school, f)
        pos, neg = val['positives'], val['negatives']
        if val['N'] != N or not pos <= original or neg & original or pos & covered:
            raise ValueError(f'Invalid validation examples in {school} fold {f}')
        covered.update(pos)
        by_fold[f] = {}
        for d, count in zip(bp.ORDERS, totals):
            train = {e for e in original-pos if len(e)==d}
            by_fold[f][d] = train
            npos = sum(len(e)==d for e in pos)
            nneg = sum(len(e)==d for e in neg)
            if npos != nneg or npos not in (count//5, math.ceil(count/5)):
                raise ValueError(f'Invalid split counts for fold {f}, order {d}')
            audit.append(dict(school=school, K=K, N=N, fold=f, order=d, train=len(train),
                              val_pos=npos, val_neg=nneg, scale=d*(d-1)*len(train)/N**2,
                              val_id_2=ids[f]))
    if covered != original or len(set(ids.values())) != 5:
        raise ValueError('Incomplete or duplicate folds')
    for ts in groups:
        t = ts[0]
        orders = tuple(map(int, t['orders'].split('-')))
        g = bp.training_graph(str(data), school, t['fold'], N, orders)
        if graph_edges(g) != set().union(*(by_fold[t['fold']][d] for d in orders)):
            raise ValueError('Order selection changed the training samples')
    return ids, audit


def run_one(t):
    key = '{school}_{fold}_{seed}_{restart}_{orders}_{mode}'.format(**t)
    path = Path(t['output'])/'runs'/(key+'.json')
    if not path.exists():
        return bp.run_task(t)
    row = bp.read_json(path)
    if any(row[k] != t[k] for k in ('K','N','orders','mode','fold','school','seed','init_seed','restart')):
        raise ValueError(f'Checkpoint metadata mismatch: {path}')
    if row['status'] == 'ok' and not path.with_suffix('.npz').exists():
        raise ValueError(f'Checkpoint arrays missing: {path}')
    return row


def select_groups(args, school, cache, data):
    K = args.K if args.K is not None else CONFIG[school][1]
    limit = args.mp_iter if args.mp_iter is not None else CONFIG[school][3]
    if not 2 <= K <= CONFIG[school][0]:
        raise ValueError(f'{school} 需要 2 <= K <= {CONFIG[school][0]}')
    if args.mp_patience > limit or args.final_bp_patience > args.final_bp_iter:
        raise ValueError('BP 迭代上限不能小于对应的 patience')
    lookup = {(ts[0]['orders'],ts[0]['fold']):ts for ts in prepare(cache,data,school)}
    groups = []
    for key in args.keys:
        for f in args.folds:
            ts = lookup[key,f]
            for t in ts:
                t.update(K=K,train_rounds=args.train_rounds,restart_stride=args.restart_stride)
                t['settings'] = dict(t['settings'], em_iter=args.em_iter, em_thresh=args.em_thresh,
                                     mp_iter=limit, mp_thresh=args.mp_thresh,
                                     mp_patience=args.mp_patience)
                t['controls'] = dict(t['controls'], mp_iter=args.final_bp_iter,
                                     mp_thresh=args.final_bp_thresh, patience=args.final_bp_patience,
                                     seed=args.final_bp_seed)
            groups.append(ts)
    return groups


def paired(ts, seed, val_id, restart=0, init_seed=None):
    """Fit both models with the same initialization and held-out pairs."""
    if init_seed is None:
        init_seed = seed
    pair = [run_one(dict(t, seed=seed, init_seed=init_seed, restart=restart)) for t in ts]
    if any(r['status']=='ok' and r['val_id_2']!=val_id for r in pair):
        raise ValueError('Held-out pairs changed')
    if all(r['status']=='ok' for r in pair):
        if not pair[0]['init_id'] or pair[0]['init_id']!=pair[1]['init_id']:
            raise ValueError('Different initial BP states')
        if pair[0]['orders']=='2' and abs(pair[0]['val_auc_2']-pair[1]['val_auc_2'])>1e-10:
            raise ValueError('The two models must agree on order 2 alone')
    return pair


def run_seed(ts, seed, val_id):
    """Pair the two models separately for each restart of a base seed."""
    rows = []
    for restart in range(ts[0]['train_rounds']):
        init_seed = seed + restart*ts[0]['restart_stride']
        rows.extend(paired(ts, seed, val_id, restart=restart, init_seed=init_seed))
    return rows


def protocol(school, data, sample):
    """断点绑定计算条件。调整起始种子、数量、筛选数或并行度可以复用重合的种子。"""
    import rust_hysbm
    import scipy
    archive, source, _ = bp.SCHOOLS[school]
    files = [Path(__file__), ROOT/'D_realdata_W_compare.py', ROOT/'realdata_group_search.py',
             ROOT/'rust_hysbm/Cargo.lock', ROOT/'rust_hysbm/Cargo.toml',
             *(ROOT/'rust_hysbm/src').rglob('*.rs'), *(ROOT/'src').rglob('*.py')]
    inputs = [data/source, data/f'{school}_school_meta.csv',
              data/archive/'cv5/split_manifest.json', data/archive/'protocol.json']
    binary = Path(rust_hysbm.__file__)
    native = [f for f in binary.parent.glob('rust_hysbm*') if f.suffix in ('.so','.pyd')]
    return dict(school=school, data_dir=str(data), modes=list(MODES),
                parameters={k: sample[k] for k in ('N','K','settings','controls','prior_floor','restart_stride')},
                python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                rust={f.name: bp.digest_file(f) for f in native},
                code={str(f.relative_to(ROOT)): bp.digest_file(f) for f in files},
                inputs={str(f.relative_to(data)): bp.digest_file(f) for f in inputs})


def run_seeds(groups, ids, seeds, n_jobs, worker=run_seed):
    # 同一折、同一阶集合的种子连续入队。每个任务内两个模型共用同一个种子。
    jobs = ((ts, int(seed), ids[ts[0]['fold']]) for ts in groups for seed in seeds)
    completed, joint = Counter(), Counter()
    rows = []
    n_jobs = min(n_jobs, len(groups)*len(seeds))
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context('spawn')) as pool:
        pending = {}
        while True:
            while len(pending) < 2*n_jobs:
                args = next(jobs, None)
                if args is None:
                    break
                ts, seed, _ = args
                pending[pool.submit(worker, *args)] = (ts[0]['orders'], ts[0]['fold'], seed)
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for task in done:
                order, fold, seed = pending.pop(task)
                pair = task.result()
                example = groups[0][0]
                rounds = example['train_rounds']
                if len(pair)!=2*rounds:
                    raise ValueError('Incomplete restarts')
                valid = False
                for j in range(rounds):
                    batch = pair[2*j:2*j+2]
                    expect = (order,fold,seed,j,seed+j*example['restart_stride'])
                    if (tuple(r['mode'] for r in batch)!=MODES or
                            any((r['orders'],r['fold'],r['seed'],r['restart'],r['init_seed'])
                                != expect for r in batch)):
                        raise ValueError('Invalid seed, restart or model in worker result')
                    valid |= all(r['status']=='ok' for r in batch)
                rows.extend(pair)
                key = (order,fold)
                completed[key] += 1
                joint[key] += int(valid)
                if completed[key] % 10 == 0 or completed[key] == len(seeds):
                    print(f"{pair[0]['school']} D={order} fold={fold} "
                          f"seeds={completed[key]}/{len(seeds)} joint={joint[key]}", flush=True)
    return rows


def add_contrast(result, name, diff):
    # 五折等权。任一折缺失，五折均值与区间均保留 NaN。
    mean = diff.mean(axis=1)
    half = (2.7764451052 * diff.std(axis=1, ddof=1) * np.sqrt(1/5+1/4)
            if diff.shape[1]==5 else np.full_like(mean,np.nan))
    result[name+'_fold'] = diff
    result[name+'_mean'] = mean
    result[name+'_ci95'] = np.stack([mean-half, mean+half], axis=-1)


def seed_scores(values, ok):
    # 先对同一基础种子内的有效重复取平均，防止重启成功次数多的种子权重更大。
    count = ok.sum(axis=3)[...,None]
    total = np.where(ok[...,None], values, 0.).sum(axis=3)
    return np.divide(total,count,out=np.full_like(total,np.nan),where=count>0)


def summarize(result, name, mask, required, values):
    count = mask.sum(axis=2)
    valid = count >= required
    result[name+'_count'] = count
    result[name+'_complete'] = valid
    # 先平均同折内种子，再按五折计算均值和样本标准差。
    total = np.where(mask[...,None], values, 0.).sum(axis=2)
    fold = np.full_like(total, np.nan)
    np.divide(total, count[...,None], out=fold, where=valid[...,None])
    result[name+'_fold_nmi'] = fold[...,5]
    auc = fold[...,:5]
    result[name+'_fold_auc'] = auc
    result[name+'_auc_mean'] = auc.mean(axis=1)
    result[name+'_auc_sd'] = (auc.std(axis=1, ddof=1) if auc.shape[1]>1
                              else np.full_like(auc[:,0],np.nan))
    # A：同一模型、同一折对照仅二阶。B：同集合、同一折共享减分阶。
    keys = result['order_sets']
    delta = (auc[...,0]-auc[keys.index('2'),:,:,0] if '2' in keys
             else np.full_like(auc[...,0],np.nan))
    add_contrast(result, name+'_A', delta)
    add_contrast(result, name+'_B', auc[:,:,0,:]-auc[:,:,1,:])


def first_successes(ok, keep):
    return ok & (ok.cumsum(axis=2) <= keep) if keep else ok.copy()


def collect_results(rows, seeds, keep, ids, audit, config, cache):
    """单次统计数组的维度为阶集合、折、基础种子、重复编号、模型。"""
    N, K = config['parameters']['N'], config['parameters']['K']
    keys, folds, rounds = config['order_sets'], config['folds'], config['train_rounds']
    shape = (len(keys), len(folds), len(seeds), rounds, len(MODES))
    if len(rows) != np.prod(shape):
        raise ValueError('Incomplete seed range')
    result = dict(school=config['school'], N=N, K=K, seeds=seeds, keep=keep,
                  order_sets=keys, folds=folds, modes=MODES, metrics=METRICS,
                  restarts=np.arange(rounds), train_rounds=rounds, has_baseline='2' in keys,
                  init_seeds=seeds[:,None]+config['parameters']['restart_stride']*np.arange(rounds),
                  split_seed=234, split_folds=np.arange(5),
                  orders=np.arange(2,6), val_id_2=[ids[f] for f in folds],
                  protocol=json.dumps(config, ensure_ascii=False, sort_keys=True),
                  status=np.full(shape,'',dtype='U24'), init_id=np.full(shape,'',dtype='U64'),
                  fit_index=np.full(shape,-1,dtype=int))
    for field in ('train','val_pos','val_neg','scale'):
        matrix = np.empty((5,4), dtype=float if field=='scale' else int)
        for r in audit:
            matrix[r['fold'],r['order']-2] = r[field]
        result['split_'+field] = matrix
    fields = ['train_auc','val_auc','nmi','gap','em_iters','bp_steps','inner_limit',
              'em_ok','residual','bp_closure','delta_em','max_p','max_scale_error',
              'empty_map','min_soft_occupancy']
    fields.extend(f'{key}_{d}' for key in ('train_auc','val_auc','beta','target','realized')
                  for d in range(2,6))
    for k in fields:
        result[k] = np.full(shape, np.nan)

    # 只为成功的拟合分配参数空间。fit_index=-1 表示没有可用的模型。
    success = sum(r['status']=='ok' for r in rows)
    steps = config['parameters']['settings']['em_iter']
    for k, dims in [('n',(K,)), ('q',(N,K)), ('p',(4,K,K)),
                    ('n_diff',(steps,)), ('c_diff',(steps,))]:
        result[k] = np.full((success,*dims),np.nan)
    def index(row):
        return (keys.index(row['orders']), folds.index(row['fold']),
                row['seed']-int(seeds[0]), row['restart'], MODES.index(row['mode']))
    errors = {}
    j = 0
    for r in sorted(rows, key=index):
        i = index(r)
        if result['status'][i] or r['school'] != config['school'] or not 0 <= i[2] < len(seeds):
            raise ValueError('Unexpected result key')
        result['status'][i] = r['status']
        result['init_id'][i] = r.get('init_id') or ''
        for k in fields:
            if k in r:
                result[k][i] = r[k]
        if r.get('error'):
            errors[str(i)] = r['error']
        if r['status']!='ok':
            continue
        key = '{school}_{fold}_{seed}_{restart}_{orders}_{mode}'.format(**r)
        with np.load(cache/'runs'/(key+'.npz'), allow_pickle=False) as fit:
            layers = np.asarray(fit['orders'],dtype=int)
            if sorted(layers.tolist()) != list(map(int,keys[i[0]].split('-'))):
                raise ValueError(f'Order mismatch: {key}')
            result['fit_index'][i] = j
            result['n'][j] = fit['n']
            result['q'][j] = fit['q']
            result['p'][j,layers-2] = fit['p']
            for k in ('n_diff','c_diff'):
                values = fit[k]
                result[k][j,:len(values)] = values
        j += 1

    result['errors'] = json.dumps(errors,ensure_ascii=False)
    ok = result['status']=='ok'
    joint_round = ok.all(axis=4)
    model_seed = ok.any(axis=3)
    joint = joint_round.any(axis=3)
    result.update(ok=ok, joint_round_ok=joint_round, seed_ok=model_seed, joint_ok=joint,
                  ok_count=model_seed.sum(axis=2), ok_rate=model_seed.mean(axis=2),
                  joint_count=joint.sum(axis=2), joint_rate=joint.mean(axis=2),
                  ok_round_count=ok.sum(axis=(2,3)), ok_round_rate=ok.mean(axis=(2,3)),
                  joint_round_count=joint_round.sum(axis=(2,3)),
                  joint_round_rate=joint_round.mean(axis=(2,3)),
                  target_met=joint.sum(axis=2)>=max(1,keep))
    # 只有此处筛选，所有候选种子均已执行完毕。并行完成顺序不参与筛选。
    result['paired_mask'] = first_successes(joint,keep)
    result['separate_mask'] = first_successes(model_seed,keep)
    raw = np.stack([result[k] for k in ('val_auc_2','val_auc_3','val_auc_4',
                                       'val_auc_5','val_auc','nmi')], axis=-1)
    paired = seed_scores(raw, joint_round[...,None])
    separate = seed_scores(raw, ok)
    result['joint_seed_auc'] = paired[...,:5]
    result['separate_seed_auc'] = separate[...,:5]
    summarize(result, 'paired', np.repeat(result['paired_mask'][...,None],2,axis=3),
              max(1,keep), paired)
    summarize(result, 'all_joint', np.repeat(joint[...,None],2,axis=3), 1, paired)
    summarize(result, 'separate', result['separate_mask'], max(1,keep), separate)
    return result


def save_results(path, result):
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **result)
    os.replace(temp, path)


def tag(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:12]


def run_school(args, school):
    from rust_hysbm import compute_psi_all_loop_p_data, compute_psi_tilde_all_loop_p
    from src.model.loop_hypergraph_block_model_rust_revision import loop_HypergraphBlockModel

    out, data = args.output.resolve()/school, args.data_dir.resolve()
    groups = select_groups(args, school, out, data)
    ids, audit = check_inputs(groups, data)
    sample = groups[0][0]
    conditions = protocol(school,data,sample)
    cache = out/'_checkpoints'/tag(conditions)
    for ts in groups:
        for t in ts:
            t['output'] = str(cache)
    config = dict(conditions, order_sets=args.keys, folds=args.folds, train_rounds=args.train_rounds)
    start, stop = args.seed_start, args.seed_start+args.n_seeds
    target = out/(f"Table_IV_K{sample['K']}_{start}-{stop-1}_R{args.train_rounds}_"
                  f"keep{args.keep}_{tag(config)}.npz")
    print(f"OK: {school} K={sample['K']}, split=234, folds={args.folds}, "
          f"order_sets={args.keys}, seeds={start}..{stop-1}, workers={args.n_jobs}", flush=True)
    print(f"{len(groups)} groups x {args.n_seeds} seeds x {args.train_rounds} starts x 2 models"
          f" = {len(groups)*args.n_seeds*args.train_rounds*2} fits. "
          f"EM={args.em_iter}, BP={sample['settings']['mp_iter']}, final BP={args.final_bp_iter}",
          flush=True)
    if '2' not in args.keys:
        print('No {2} baseline requested. A contrasts will be NaN.', flush=True)
    if len(args.folds)!=5:
        print('Subset of folds. Five-fold intervals will be NaN.', flush=True)
    print('Output:', target, flush=True)
    manifest = cache/'protocol.json'
    if manifest.exists():
        if bp.read_json(manifest) != conditions:
            raise ValueError('Checkpoint protocol mismatch. Use a different --output directory.')
    elif cache.exists() and any(cache.iterdir()):
        raise ValueError('Missing checkpoint protocol. Choose a different --output directory.')
    if args.dry_run:
        return
    if not manifest.exists():
        bp.write_json(manifest, conditions)
    (cache/'runs').mkdir(exist_ok=True)
    seeds = np.arange(start, stop, dtype=np.int64)
    rows = run_seeds(groups, ids, seeds, args.n_jobs)
    result = collect_results(rows, seeds, args.keep, ids, audit, config, cache)
    save_results(target, result)
    print(f"Saved {target}, {int(result['ok'].sum())}/{len(rows)} successful fits, "
          f"{int(result['target_met'].sum())}/{len(groups)} groups meet the paired target.",
          flush=True)
    if not result['target_met'].all():
        print('Insufficient pairs: see joint_count and target_met. '
              'Incomplete paired summaries are NaN. All attempted seeds are saved.', flush=True)


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        sets = parse_orders(args.orders,args.order_sets)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    args.keys = ['-'.join(map(str,ds)) for ds in sets]
    if len(set(args.folds))!=len(args.folds):
        parser.error('Do not repeat folds')
    if min(args.n_seeds, args.n_jobs, args.train_rounds, args.restart_stride, args.em_iter,
           args.mp_patience, args.final_bp_iter, args.final_bp_patience)<1 or args.keep<0:
        parser.error('Counts must be positive. Use --keep 0 to keep all successes.')
    if not all(np.isfinite(x) and x>0 for x in
               (args.em_thresh,args.mp_thresh,args.final_bp_thresh)):
        parser.error('Thresholds must be finite and positive.')
    if args.train_rounds>1 and args.n_seeds>args.restart_stride:
        parser.error('Increase --restart-stride to at least --n-seeds to avoid duplicate starts.')
    if (args.seed_start<0 or not 0<=args.final_bp_seed<2**32 or
            args.seed_start+args.n_seeds+(args.train_rounds-1)*args.restart_stride>2**32):
        parser.error('Seeds including restarts must be in 0..2**32-1.')
    return args


# Original early-stopping search and CSV reports (--legacy).
def run_group(ts, val_id, selection):
    out = Path(ts[0]['output'])
    order, fold = ts[0]['orders'], ts[0]['fold']
    path = out/'progress'/f'{order}_fold{fold}.csv'
    history, matched = [], []
    own = {mode: [] for mode in MODES}
    for seed in range(FIRST, FIRST+LIMIT):
        rows = paired(ts, seed, val_id)
        both = all(r['status']=='ok' for r in rows)
        if both:
            matched.extend(rows)
        for row in rows:
            dest = own[row['mode']]
            if row['status']=='ok' and len(dest)<TARGET:
                dest.append(row)
        rec = dict(orders=order, fold=fold, seed=seed, share=rows[0]['status'],
                   differ=rows[1]['status'], both=both)
        history.append(rec)
        bp.write_csv(path, list(rec), history)
        if selection=='paired' and len(matched)==2*TARGET:
            break
        if selection=='separate' and all(len(v)==TARGET for v in own.values()):
            break
    print(f'D={order} fold={fold} attempts={len(history)} joint={len(matched)//2} '
          f'shared={sum(x["share"]=="ok" for x in history)} '
          f'order-specific={sum(x["differ"]=="ok" for x in history)}', flush=True)
    return matched, own['w-share']+own['w-differ'], history


def report(out, results, selection):
    attempts = sorted((r for _, _, history in results for r in history),
                      key=lambda r:(r['orders'], r['fold'], r['seed']))
    bp.write_csv(out/'all_attempts.csv', list(attempts[0]), attempts)
    counts = []
    for _, _, history in results:
        n = len(history)
        s = sum(r['share']=='ok' for r in history)
        d = sum(r['differ']=='ok' for r in history)
        b = sum(r['both'] for r in history)
        counts.append(dict(orders=history[0]['orders'],fold=history[0]['fold'],attempts=n,
                           shared_ok=s, specific_ok=d, joint_ok=b, shared_rate=s/n,
                           specific_rate=d/n, joint_rate=b/n))
    counts.sort(key=lambda r:(r['orders'],r['fold']))
    bp.write_csv(out/'convergence.csv', list(counts[0]), counts)
    complete = True
    for kind, index in [('separate',1), ('paired',0)]:
        if kind=='paired' and selection=='separate':
            continue
        rows = sorted((r for part in results for r in part[index]),
                      key=lambda r:(r['orders'], r['fold'], r['seed'], r['mode']))
        folder = out/kind
        folder.mkdir(exist_ok=True)
        if rows:
            bp.write_csv(folder/'accepted.csv', list(dict.fromkeys(k for r in rows for k in r)), rows)
        is_full = len(rows) == 2*TARGET*40
        if not is_full:
            if kind==selection:
                complete = False
            print(f'Incomplete {kind} selection: see {out/"convergence.csv"}', flush=True)
            folder = folder/'partial'
            folder.mkdir(exist_ok=True)
        table_report(folder, rows, kind)
    return complete


def contrast(left, right, **keys):
    diff = [x-y for x,y in zip(left,right)]
    avg = fmean(diff)
    # Approximate corrected CV interval for a single five-fold split.
    half = 2.7764451052 * stdev(diff) * math.sqrt(1/5+1/4)
    return dict(**keys, mean_left=fmean(left), mean_right=fmean(right),
                **{f'delta_fold_{i}': x for i,x in enumerate(diff)},
                delta=avg, low95=avg-half, high95=avg+half)


def table_report(out, rows, kind):
    if any(len({r['val_id_2'] for r in rows if r['fold']==f})>1 for f in range(5)):
        raise ValueError('Held-out pairs changed across order sets')
    groups = defaultdict(list)
    for r in rows:
        groups[r['orders'],r['fold'],r['mode']].append(r)
    table, scores, common, by_mode, baseline = [], [], [], [], {}
    for ds in ORDERS:
        key = '-'.join(map(str, ds))
        # In a partial report, omit a set if either method lacks a full five-fold panel.
        if any(len(groups[key,f,m])!=TARGET for f in range(5) for m in MODES):
            continue
        panel = {}
        for f in range(5):
            seeds = [{r['seed'] for r in groups[key,f,m]} for m in MODES]
            if any(len(s)!=TARGET for s in seeds) or (kind=='paired' and seeds[0]!=seeds[1]):
                raise ValueError('Invalid seed selection')
        for mode in reversed(MODES):
            item = dict(orders=key, mode=mode)
            for f in range(5):
                batch = groups[key,f,mode]
                row = dict(orders=key, mode=mode, fold=f, n=len(batch), val_id_2=batch[0]['val_id_2'])
                for d in [2,3,4,5,'w']:
                    col = 'val_auc' if d=='w' else f'val_auc_{d}'
                    row[f'AUC{d}'] = fmean(r[col] for r in batch) if d in ds or d=='w' else ''
                scores.append(row)
            for d in [2,3,4,5,'w']:
                name = f'AUC{d}'
                if d!='w' and d not in ds:
                    item[name] = '---'
                    continue
                vals = [r[name] for r in scores[-5:]]
                panel[mode,name] = vals
                item[name] = f'{fmean(vals):.4f} ± {stdev(vals):.4f}'
                if d==2:
                    if ds==[2]:
                        baseline[mode] = vals
                    if mode in baseline:
                        common.append(contrast(vals, baseline[mode], orders=key, mode=mode))
            table.append(item)
        for d in [*ds,'w']:
            name = f'AUC{d}'
            by_mode.append(contrast(panel['w-share',name], panel['w-differ',name],
                                    orders=key, metric=name))
    for filename, records in [('fold_scores.csv',scores), ('Table_IV.csv',table),
                              ('A_common_AUC2.csv',common), ('B_shared_minus_specific.csv',by_mode)]:
        if records:
            bp.write_csv(out/filename, list(records[0]), records)


def legacy_run_school(args, school):
    out, data = args.output.resolve()/school, args.data_dir.resolve()
    groups = prepare(out, data, school)
    ids, audit = check_inputs(groups, data)
    archive, source, _ = bp.SCHOOLS[school]
    from rust_hysbm import compute_psi_all_loop_p_data, compute_psi_tilde_all_loop_p
    import rust_hysbm
    from src.model.loop_hypergraph_block_model_rust_revision import loop_HypergraphBlockModel
    print(f'OK: {school} K={CONFIG[school][1]}, seed=234, 8 sets x 5 folds. Native BP only.',
          'Selection:', args.selection, 'target:', TARGET, 'per set/fold.',
          'fold 0 train/val+:', [(r['train'],r['val_pos']) for r in audit[:4]], flush=True)
    if args.dry_run:
        return True
    files = [Path(__file__), *ROOT.glob('D_realdata_W*.py'), ROOT/'realdata_group_search.py',
             *(ROOT/'src').rglob('*.py'),
             *(ROOT/'rust_hysbm/src').rglob('*.rs'), ROOT/'rust_hysbm/Cargo.lock']
    manifest = dict(rust_build={f.name:bp.digest_file(f) for f in Path(rust_hysbm.__file__).parent.glob('rust_hysbm*') if f.suffix in ('.so','.pyd')},
                    engine='rust_hysbm', selection=args.selection, first=FIRST, target=TARGET, limit=LIMIT, tasks=groups,
                    code={str(f.relative_to(ROOT)):bp.digest_file(f) for f in files},
                    source=bp.digest_file(data/source), meta=bp.digest_file(data/f'{school}_school_meta.csv'),
                    split=bp.digest_file(data/archive/'cv5/split_manifest.json'))
    protocol = out/'protocol.json'
    if protocol.exists():
        if bp.read_json(protocol) != manifest:
            raise SystemExit('Protocol changed. Choose a new --output directory.')
    else:
        if out.exists() and any(out.iterdir()):
            raise SystemExit('Output is not empty. Choose a new --output directory.')
        bp.write_json(protocol, manifest)
    bp.write_csv(out/'split_check.csv', list(audit[0]), audit)
    for sub in ('progress','runs'):
        (out/sub).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(args.n_jobs,40)) as pool:
        jobs = [pool.submit(run_group, ts, ids[ts[0]['fold']], args.selection) for ts in groups]
        results = [j.result() for j in as_completed(jobs)]
    complete = report(out,results,args.selection)
    if complete:
        print(out/args.selection/'Table_IV.csv')
    return complete


def legacy_main(argv):
    parser = argparse.ArgumentParser(
        prog=Path(__file__).name + ' --legacy',
        description='Stop each group once the requested models have ten successes and save CSV reports.',
    )
    parser.add_argument('--school', choices=['high','primary','both'], default='both')
    parser.add_argument('--data-dir', type=Path, default=bp.DATA)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--selection', choices=['paired','separate'], default='paired',
                        help='Stop at 10 joint passes, or at 10 passes for each model')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--dry-run', action='store_true', help='Check inputs and imports without training')
    args = parser.parse_args(argv)
    if args.n_jobs < 1:
        parser.error('--n-jobs must be positive')
    if args.output is None:
        args.output = ROOT/('results_native_'+args.selection)
    schools = list(CONFIG) if args.school=='both' else [args.school]
    incomplete = []
    for school in schools:
        if not legacy_run_school(args, school):
            incomplete.append(school)
    if incomplete:
        raise SystemExit('Seed budget reached before all targets were met: '+', '.join(incomplete))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['--legacy']:
        return legacy_main(argv[1:])
    args = parse_args(argv)
    for school in (['high','primary'] if args.school=='both' else [args.school]):
        run_school(args,school)


if __name__=='__main__':
    main()
