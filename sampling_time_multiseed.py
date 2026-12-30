#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""时间 DCHSBM 多种子采样入口：只生成数据，不执行 BP 或绘图。

    python sampling_time_multiseed.py --dry-run
    python -u sampling_time_multiseed.py --experiments eta r T --n-jobs 4
    python -u inference_time_multiseed.py --sample-plan data/synthetic_loop/time_dchsbm/sampling_plan.json

模型/扫描参数集中于本文件 DEFAULT_*；BP 参数在 inference_time_multiseed.py。
修改 eta/r 重新采样；同一 (eta,r,epsilon,seed) 下的不同 T 共用最长轨迹的前缀。
采样结果放在 --output-dir/samples/；sampling_plan.json 记录真实参数、样本编号和
所需时间窗口；sampling_plan_<id>.json 是对应计划的固定名称，供分别提交不同实验。
推断读取计划，不必重新输入采样参数。转移数据时连同 samples/ 和计划文件一起复制。
重复相同命令复用完整样本，失败任务保留日志并在下次重试。不需要编译 Rust。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np




# ==================== 可直接修改的实验参数 ====================
DEFAULT_N = 10000                       # 每个快照的节点数，先用 --N 1000 检查流程
DEFAULT_K = 4                           # 社区数；n_a=1/K
DEFAULT_ORDERS = [2, 3]                  # 三阶及以上支持独立活动或共享符号方向
DEFAULT_C_BY_ORDER = {2: 4., 3: 12., 5: 24.}  # cbar_d；nu_d=cbar_d/(d-1)
DEFAULT_DELTA_BY_ORDER = {2: .8, 3: .8, 5: .8}  # theta=1±Delta，各阶总体均值1
DEFAULT_ZETA = 0.                       # 同时刻两个阶的活动相关参数
DEFAULT_ETA = .8                        # 标签保持率，不是标签实际不变率
DEFAULT_R = .5                          # 整个活动向量保持率，不是超边保留率
DEFAULT_T = 40                          # eta/r 扫描的快照数
DEFAULT_ETA_VALUES = [0., .3, .6, .8, .9, 1.]
DEFAULT_R_VALUES = [0., .25, .5, .75, 1.]
DEFAULT_T_VALUES = [1, 2, 5, 10, 20, 30]
DEFAULT_EPS_LIST = [i / 1000 for i in range(50, 701, 25)]
DEFAULT_EPS_R_LIST = [i / 1000 for i in range(440, 551, 5)]
DEFAULT_NUM_SAMPLES = 5                 # 独立图序列数量，不是 BP 重启次数
DEFAULT_SEED_BASE = 123                 # 生成独立采样种子列表
SCHEMA_VERSION = 3  # 独立采样任务版本；与 JSON 计划格式 schema=1 分开编号



def canonical_json(value):
    """输入可序列化对象，输出稳定 JSON；键排序保证相同配置生成相同任务编号。"""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)



def config_digest(value):
    """输入参数字典，输出 SHA256 摘要；任务编号由模型/算法参数而非运行时间决定。"""
    return hashlib.sha256(canonical_json(value).encode('utf-8')).hexdigest()



def digest_file(path):
    """输入文件路径，分块读取并输出 SHA256；用于续跑时核对已发布样本和结果。"""
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()



def write_json_atomic(path, value):
    """输入目标路径和对象，原子写入 JSON；中断时不会留下半份完成标记。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)



def parse_arguments(argv=None):
    """解析并集中检查参数，输入命令行列表，输出含阶数映射及采样种子的 Namespace。

    cbar_d=(d-1)*nu_d；epsilon=c_out/c_in；lambda=(1-epsilon)/(1+(K-1)*epsilon)。
    显式 --eps-list/--eps-range 使用给定网格；默认网格在各理论边界附近自动加密。
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', '--save-dir', type=Path, default=Path('data/synthetic_loop/time_dchsbm'))
    parser.add_argument('--experiments', nargs='+', choices=['eta', 'r', 'T'], default=['eta', 'r', 'T'])
    parser.add_argument('--N', type=int, default=DEFAULT_N)
    parser.add_argument('--K', type=int, default=DEFAULT_K)
    parser.add_argument('--orders', type=int, nargs='+', default=DEFAULT_ORDERS)
    parser.add_argument('--c-by-order', '--c_by_order', nargs='+', help='例如 2=4 3=12；输入 cbar，不除以 N')
    parser.add_argument('--deltas', type=float, nargs='+', help='按 --orders 的顺序输入活动幅度')
    parser.add_argument('--activity-signs', type=int, nargs='+',
                        help='按 --orders 顺序给出 ±1，构造共享二值变量的完全正负相关活动')
    parser.add_argument('--zeta', type=float, default=DEFAULT_ZETA)
    parser.add_argument('--eta', type=float, default=DEFAULT_ETA)
    parser.add_argument('--r', type=float, default=DEFAULT_R)
    parser.add_argument('--T', type=int, default=DEFAULT_T)
    parser.add_argument('--eta-values', type=float, nargs='+', default=DEFAULT_ETA_VALUES)
    parser.add_argument('--r-values', type=float, nargs='+', default=DEFAULT_R_VALUES)
    parser.add_argument('--T-values', type=int, nargs='+', default=DEFAULT_T_VALUES)
    grids = parser.add_mutually_exclusive_group()
    grids.add_argument('--eps-list', type=float, nargs='+')
    grids.add_argument('--eps-range', type=float, nargs=3, metavar=('MIN', 'MAX', 'STEP'))
    parser.add_argument('--refine', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--refine-width', type=float, default=.02)
    parser.add_argument('--refine-step', type=float, default=.005)
    parser.add_argument('--num-samples', '--num_samples', type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument('--seed-base', type=int, default=DEFAULT_SEED_BASE)
    parser.add_argument('--sample-seeds', type=int, nargs='+')
    parser.add_argument('--count-method', choices=['exact', 'approx'], default='exact')
    parser.add_argument('--max-hyperedges', type=int, default=1_000_000)
    parser.add_argument('--max-compositions', type=int, default=100_000)
    parser.add_argument('--n-jobs', '--n_jobs', type=int, default=1, help='同时运行的外部 Python 任务数')
    parser.add_argument('--threads-per-job', type=int, default=1, help='子进程线程上限（采样不调用 Rust）')
    parser.add_argument('--dry-run', action='store_true', help='仅打印采样计划，不创建输出')
    args = parser.parse_args(argv)
    positive = ['N', 'K', 'T', 'num_samples',
                'n_jobs', 'threads_per_job', 'max_hyperedges', 'max_compositions']
    if any(getattr(args, key) < 1 for key in positive) or args.K < 2 or args.N < args.K:
        parser.error('Require positive sizes/counts and N >= K >= 2')
    if not 1 <= len(args.orders) <= 16 or len(set(args.orders)) != len(args.orders) or any(d < 2 or d > args.N for d in args.orders):
        parser.error('--orders must contain 1 to 16 distinct integers in [2,N]')
    if args.activity_signs is not None:
        if len(args.activity_signs) != len(args.orders) or any(s not in (-1, 1) for s in args.activity_signs):
            parser.error('--activity-signs must supply one +1 or -1 per order')
        args.activity_signs = dict(zip(args.orders, args.activity_signs))
    try:
        if args.c_by_order is None:
            c = {d: DEFAULT_C_BY_ORDER[d] for d in args.orders}
        else:
            pairs = [item.split('=', 1) for item in args.c_by_order]
            c = {int(d): float(v) for d, v in pairs}
            if len(c) != len(pairs):
                raise ValueError('Repeated affinity order')
        delta = ({d: DEFAULT_DELTA_BY_ORDER[d] for d in args.orders} if args.deltas is None
                 else dict(zip(args.orders, args.deltas)))
        if args.deltas is not None and len(args.deltas) != len(args.orders):
            raise ValueError('One delta per order is required')
        if set(c) != set(args.orders) or any(not np.isfinite(v) or v < 0 for v in c.values()):
            raise ValueError('cbar must be finite/nonnegative and cover selected orders exactly')
        if any(not np.isfinite(v) or not 0 <= v < 1 for v in delta.values()):
            raise ValueError('Activity amplitudes must lie in [0,1)')
    except (ValueError, KeyError) as error:
        parser.error(f'Invalid order parameters: {error}; explicitly supply --c-by-order and --deltas for new orders')
    args.orders = sorted(args.orders)
    args.c_by_order, args.delta_by_order = c, delta
    args.deltas = [delta[d] for d in args.orders]
    probabilities = [args.eta, args.r, *args.eta_values, *args.r_values]
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in probabilities):
        parser.error('eta and r probabilities must lie in [0,1]')
    if not np.isfinite(args.zeta) or not -1 <= args.zeta <= 1 or any(t < 1 for t in args.T_values):
        parser.error('Require zeta in [-1,1] and positive window lengths')
    if args.activity_signs is not None and args.zeta != 0:
        parser.error('--activity-signs cannot be combined with nonzero zeta')
    if len(args.orders) > 2 and args.zeta != 0:
        parser.error('Three or more orders require zeta=0 (independent activities)')
    if any(not np.isfinite(v) or v <= 0 for v in (args.refine_width, args.refine_step)):
        parser.error('Refinement width/step must be positive and finite')
    if args.eps_range is not None:
        lo, hi, step = args.eps_range
        if not all(np.isfinite(args.eps_range)) or not 0 <= lo <= hi <= 1 or step <= 0:
            parser.error('Require 0 <= MIN <= MAX <= 1 and STEP > 0')
        args.eps_list = [round(float(v), 12) for v in np.arange(lo, hi + step * 1e-8, step)]
    if args.eps_list is not None:
        if any(not np.isfinite(v) or not 0 <= v <= 1 for v in args.eps_list):
            parser.error('epsilon must lie in [0,1]')
        args.eps_list = sorted(set(args.eps_list))
        args.refine = False
    if args.seed_base < 0:
        parser.error('Seeds must be nonnegative')
    if args.sample_seeds is None:
        args.sample_seeds = [int(v) for v in np.random.default_rng(args.seed_base).integers(0, 2**31 - 1, args.num_samples)]
    if any(v < 0 for v in args.sample_seeds) or len(set(args.sample_seeds)) != len(args.sample_seeds):
        parser.error('Sample seeds must be nonnegative and distinct')
    args.num_samples = len(args.sample_seeds)
    for name in ('experiments', 'eta_values', 'r_values', 'T_values'):
        setattr(args, name, list(dict.fromkeys(getattr(args, name))))
    args.project_dir = args.project_dir.resolve()
    if not args.output_dir.is_absolute():
        args.output_dir = args.project_dir / args.output_dir
    args.output_dir = args.output_dir.resolve()
    return args


def inspect_runtime(args):
    """输入采样配置，返回 Python/NumPy/SciPy 版本；不导入 Rust 或绘图库。"""
    program = "import json,sys,numpy,scipy; print(json.dumps(dict(python=sys.version.split()[0],numpy=numpy.__version__,scipy=scipy.__version__)))"
    process = subprocess.run([sys.executable, '-c', program], cwd=args.project_dir,
        capture_output=True, text=True, encoding='utf-8', errors='replace')
    if process.returncode:
        raise RuntimeError(f'Sampling Python dependency check failed:\n{process.stderr}')
    return json.loads(process.stdout.strip().splitlines()[-1])


def collect_source_hashes(project_dir, runtime):
    """输入项目目录/采样运行环境，返回实际采样依赖的摘要；不将 BP/Rust 纳入样本身份。"""
    root = Path(project_dir)
    names = ['main_sampling_dc_time.py', 'sampling_multiseed_dchsbm.py',
        'src/model/sampling_dc_time.py', 'src/model/sampling_dc.py', 'src/model/sampling.py',
        'src/model/kappa.py', 'src/model/numerical.py']
    paths = [root / name for name in names]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError('Sampling source files are missing; set --project-dir to the existing project')
    paths += [path for path in (root/'src/__init__.py', root/'src/model/__init__.py') if path.is_file()]
    return dict(sources={path.relative_to(root).as_posix(): digest_file(path) for path in sorted(paths)},
        driver_sha256=digest_file(__file__), runtime=runtime)



def plan_experiments(args, provenance):
    """输入配置与源码摘要，输出去重后的 samples/requests 实验计划。

    同一 (eta,r,epsilon,seed) 的采样长度取 max(T)；每个请求只读取前 T 层。
    g_d=lambda^2*cbar_d*[2/(d(d-1))]^2，理论边界由 calculate_threshold 计算。
    """
    source_digest = config_digest(provenance)
    cases = []
    theory_cache = {}
    for experiment in args.experiments:
        values = getattr(args, {'eta': 'eta_values', 'r': 'r_values', 'T': 'T_values'}[experiment])
        curves = []
        for value in values:
            eta, r, window = args.eta, args.r, args.T
            if experiment == 'eta':
                eta = value
            elif experiment == 'r':
                r = value
            else:
                window = value
            label = 'static' if window == 1 else f'{experiment}={value:g}'
            curves.append((label, float(eta), float(r), int(window)))
        if not any(v[0] == 'static' for v in curves):
            curves.append(('static', float(args.eta), float(args.r), 1))
        # 每一张图使用相同 epsilon 网格，包括静态参照；显式网格不再自动加密。
        eps_values = set(args.eps_list if args.eps_list is not None else
                         (DEFAULT_EPS_R_LIST if experiment == 'r' else DEFAULT_EPS_LIST))
        for curve_label, eta, r, window in curves:
            key = (eta, r, window)
            if key not in theory_cache:
                theory_cache[key] = calculate_threshold(args.orders, args.c_by_order,
                    args.delta_by_order, args.zeta, eta, r, window, args.K, activity_signs=args.activity_signs)
            boundary = theory_cache[key]['epsilon_c']
            # 活动记忆图只加密研究曲线；静态阈值通常在局部扫描范围以外。
            if args.refine and boundary is not None and not (experiment == 'r' and curve_label == 'static'):
                lo = max(0., np.floor((boundary - args.refine_width) / args.refine_step) * args.refine_step)
                hi = min(1., np.ceil((boundary + args.refine_width) / args.refine_step) * args.refine_step)
                eps_values.update(round(float(e), 12) for e in np.arange(lo, hi + args.refine_step * 1e-8, args.refine_step))
        for label, eta, r, window in curves:
            for epsilon in sorted(eps_values):
                for seed in args.sample_seeds:
                    cases.append(dict(experiment=experiment, curve_label=label, eta=eta, r=r, T=window,
                        epsilon=float(epsilon), seed=seed, theory_epsilon_c=theory_cache[(eta, r, window)]['epsilon_c']))
    longest = {}
    for case in cases:
        key = (case['eta'], case['r'], case['epsilon'], case['seed'])
        longest[key] = max(longest.get(key, 0), case['T'])
    samples, requests = {}, []
    for case in cases:
        key = (case['eta'], case['r'], case['epsilon'], case['seed'])
        sample_config = dict(schema=SCHEMA_VERSION, source_digest=source_digest, N=args.N, K=args.K,
            orders=args.orders, c_by_order={str(d): args.c_by_order[d] for d in args.orders},
            deltas=args.deltas, zeta=args.zeta, eta=case['eta'], r=case['r'], T=longest[key],
            epsilon=case['epsilon'], seed=case['seed'], count_method=args.count_method,
            max_hyperedges=args.max_hyperedges, max_compositions=args.max_compositions,
            allow_repeated=False)
        if args.activity_signs is not None:
            sample_config['activity_signs'] = {str(d): args.activity_signs[d] for d in args.orders}
        sample_id = 's_' + config_digest(sample_config)[:20]
        samples[sample_id] = dict(id=sample_id, config=sample_config)
        requests.append(dict(case, sample_id=sample_id))
    context = dict(N=args.N, K=args.K, orders=args.orders,
        c_by_order={str(d): args.c_by_order[d] for d in args.orders},
        delta_by_order={str(d): args.delta_by_order[d] for d in args.orders}, zeta=args.zeta)
    if args.activity_signs is not None:
        context['activity_signs'] = {str(d): args.activity_signs[d] for d in args.orders}
    content = dict(samples=samples, requests=requests, context=context)
    return dict(content, schema=1, plan_id=config_digest(content)[:20], source_hashes=provenance)



def build_sampling_command(args, job, destination):
    """输入采样任务和空输出路径，输出原时间采样入口命令；参数 cbar 不提前除以 N。"""
    c = job['config']
    command = [sys.executable, str(args.project_dir / 'main_sampling_dc_time.py'),
        '--N', str(c['N']), '--K', str(c['K']), '--T', str(c['T']),
        '--orders', *map(str, c['orders']), '--c_by_order',
        *(f'{d}={c["c_by_order"][str(d)]}' for d in c['orders']),
        '--deltas', *map(str, c['deltas']), '--zeta', str(c['zeta']),
        '--eta', str(c['eta']), '--r', str(c['r']), '--eps', str(c['epsilon']),
        '--seed', str(c['seed']), '--count-method', c['count_method'],
        '--max_hyperedges', str(c['max_hyperedges']), '--max_compositions', str(c['max_compositions']),
        '--save_dir', str(destination)]
    if c.get('activity_signs') is not None:
        command.extend(['--activity-signs', *(str(c['activity_signs'][str(d)]) for d in c['orders'])])
    return command



def read_completed_job(job_dir, identity):
    """输入任务目录和预期配置，校验完整标记/文件摘要，返回数据目录；未完成返回 None。

    已发布文件被修改或配置冲突时明确报错，不覆盖曾用于实验的数据。
    """
    job_dir = Path(job_dir)
    manifest_path = job_dir / 'manifest.json'
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not manifest.get('complete'):
        return None
    if manifest['config'] != identity:
        raise ValueError(f'Cached configuration mismatch: {job_dir}')
    data = (job_dir / manifest['data_dir']).resolve()
    if not data.is_relative_to(job_dir.resolve()):
        raise ValueError(f'Cached data path leaves job directory: {job_dir}')
    for name, expected in manifest['sha256'].items():
        path = (data / name).resolve()
        if not path.is_relative_to(data) or not path.is_file() or digest_file(path) != expected:
            raise ValueError(f'Published output missing/changed: {path}')
    return data



@contextmanager
def job_lock(job_dir):
    """输入任务目录，持有跨进程文件锁直到退出；异常退出自动释放，避免两个提交覆盖同一任务。"""
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    with (job_dir / '.lock').open('a+b') as stream:
        if os.fstat(stream.fileno()).st_size == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f'Another process owns this job or locking is unavailable: {job_dir}') from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)



def run_cached_job(args, kind, job, build_command, validate_output):
    """输入任务、命令构建函数和结果检查函数，复用完整结果或创建独立 attempt。

    build_command(args,job,data) 返回命令；validate_output(data,job) 检查输出。
    两个阶段复用此调度函数，各自提供命令和校验；成功后返回完成数据目录。
    每次失败保留 command.json 和 run.log，续跑产生新 attempt 而不删除旧文件。
    """
    directory = args.output_dir / kind / job['id']
    with job_lock(directory):
        cached = read_completed_job(directory, job['config'])
        if cached is not None:
            return cached
        attempts = directory / 'attempts'
        attempts.mkdir(exist_ok=True)
        attempt = Path(tempfile.mkdtemp(prefix='run_', dir=attempts))
        data = attempt / 'data'
        command = build_command(args, job, data)
        write_json_atomic(attempt / 'command.json', dict(command=command, config=job['config'],
            python=sys.executable, created_utc=datetime.now(timezone.utc).isoformat()))
        environment = os.environ.copy()
        environment.update(RAYON_NUM_THREADS=str(args.threads_per_job), OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
        with (attempt / 'run.log').open('w', encoding='utf-8') as stream:
            process = subprocess.run(command, cwd=args.project_dir, env=environment,
                                     stdout=stream, stderr=subprocess.STDOUT)
        if process.returncode:
            tail = '\n'.join((attempt / 'run.log').read_text(encoding='utf-8', errors='replace').splitlines()[-12:])
            raise RuntimeError(f'{kind} failed (exit {process.returncode}); {attempt / "run.log"}\n{tail}')
        validate_output(data, job)
        hashes = {p.relative_to(data).as_posix(): digest_file(p) for p in sorted(data.rglob('*')) if p.is_file()}
        write_json_atomic(directory / 'manifest.json', dict(complete=True, config=job['config'],
            data_dir=data.relative_to(directory).as_posix(), sha256=hashes,
            completed_utc=datetime.now(timezone.utc).isoformat()))
        return data



def execute_jobs(jobs, worker, n_jobs, label):
    """输入去重任务及执行函数，限制外部进程并发，输出成功路径和失败原因两个字典。"""
    results, errors = {}, {}
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        future_to_id = {executor.submit(worker, job): key for key, job in jobs.items()}
        for done, future in enumerate(as_completed(future_to_id), 1):
            key = future_to_id[future]
            try:
                results[key] = future.result()
                print(f'[{label} {done}/{len(jobs)}] OK {key}', flush=True)
            except Exception as error:
                errors[key] = str(error)
                print(f'[{label} {done}/{len(jobs)}] FAILED {key}: {error}', flush=True)
    return results, errors



def _report_theory_parts(orders, c_by_order, deltas, zeta, eta, r, K, activity_signs=None):
    """校验理论输入并返回 (wwᵀ, B)。

    输入：1 至 16 个互异阶数；三阶及以上 zeta=0，默认独立或使用 activity_signs 共享符号。
    输出：两个 len(orders) 方阵。公式：g0_d=cbar_d[2/(d(d-1))]²，
    w=sqrt(g0)，B=diag(w) Sigma diag(w)，Sigma_dd=Delta_d²，
    Sigma_de=zeta Delta_d Delta_e。要求 cbar>=0、0<=Delta<1、K>=2。
    """
    orders = tuple(orders)
    if not 1 <= len(orders) <= 16 or len(set(orders)) != len(orders):
        raise ValueError("orders 必须含 1 至 16 个互异阶数")
    if any(isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or d < 2 for d in orders):
        raise ValueError("阶数必须是不小于 2 的整数")
    if isinstance(K, (bool, np.bool_)) or not isinstance(K, (int, np.integer)) or K < 2:
        raise ValueError("K 必须是不小于 2 的整数")
    if not np.isfinite([zeta, eta, r]).all() or not -1 <= zeta <= 1 or not 0 <= eta <= 1 or not 0 <= r <= 1:
        raise ValueError("要求 zeta 在 [-1,1] 且 eta、r 在 [0,1]")
    if activity_signs is not None and (zeta != 0 or set(activity_signs) != set(orders)
                                       or any(activity_signs[d] not in (-1, 1) for d in orders)):
        raise ValueError("activity_signs 须覆盖每阶且值为 ±1，并要求 zeta=0")
    if len(orders) > 2 and zeta != 0:
        raise ValueError("三阶及以上目前仅支持 zeta=0 的独立活动")
    if any(d not in c_by_order or d not in deltas for d in orders):
        raise ValueError("每个阶数均须提供 cbar 和 Delta")
    c = np.array([c_by_order[d] for d in orders], dtype=float)
    delta = np.array([deltas[d] for d in orders], dtype=float)
    if not np.isfinite(c).all() or np.any(c < 0) or not np.isfinite(delta).all() or np.any((delta < 0) | (delta >= 1)):
        raise ValueError("要求有限的 cbar>=0 和 0<=Delta<1")
    degrees = np.asarray(orders, dtype=float)
    g0 = c * (2. / (degrees * (degrees - 1.))) ** 2
    w = np.sqrt(g0)
    ww = np.outer(w, w)
    if activity_signs is None:
        sigma = zeta * np.outer(delta, delta)
        np.fill_diagonal(sigma, delta ** 2)
    else:
        signed_delta = delta * np.array([activity_signs[d] for d in orders], dtype=float)
        sigma = np.outer(signed_delta, signed_delta)
    return ww, ww * sigma



def calculate_threshold(orders, c_by_order, deltas, zeta, eta, r, T, K, activity_signs=None):
    """计算有限窗口的局部失稳边界；本函数不生成经验恢复曲线。

    输入：orders 为 1 至 16 个阶数；c_by_order、deltas 以整数阶数为键；
    zeta 为双阶活动相关系数；activity_signs 指定各阶共享符号方向。
    eta/r 为标签/活动保持率，T 为快照数，K 为社区数。
    输出：字典 spectral_radius、lambda_c、epsilon_c；零谱半径时 lambda_c=None，
    同配区间不存在边界时 epsilon_c=None。
    公式：R(q)_ts=q^|t-s|，S_T=R(eta²)⊗wwᵀ+R(r eta²)⊗B；
    lambda_c=rho(S_T)^(-1/2)，epsilon_c=(1-lambda_c)/(1+(K-1)lambda_c)，
    后式仅在 lambda_c<=1 时有效。w、B 定义见 _report_theory_parts。
    """
    if isinstance(T, (bool, np.bool_)) or not isinstance(T, (int, np.integer)) or T < 1:
        raise ValueError("T 必须是正整数")
    ww, B = _report_theory_parts(orders, c_by_order, deltas, zeta, eta, r, K, activity_signs=activity_signs)
    lag = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    kernel = np.kron((eta ** 2) ** lag, ww) + np.kron((r * eta ** 2) ** lag, B)
    rho = max(0., float(np.linalg.eigvalsh(kernel)[-1]))
    lam = float(1. / np.sqrt(rho)) if rho > 0 else None
    eps = float((1. - lam) / (1. + (K - 1) * lam)) if lam is not None and lam <= 1. else None
    return {"spectral_radius": rho, "lambda_c": lam, "epsilon_c": eps}



def check_sampling_output(data, job):
    """输入采样输出目录和任务，检查 T 个快照及必要数据文件；通过返回 None。"""
    if any(not (data/name).is_file() for name in ('metadata.json', 'trajectories.npz')):
        raise RuntimeError(f'Sampler returned without required outputs: {data}')
    metadata = json.loads((data/'metadata.json').read_text(encoding='utf-8'))
    if len(metadata['snapshots']) != job['config']['T']:
        raise ValueError('Sampler returned the wrong number of snapshots')
    for snapshot in metadata['snapshots']:
        if not (data/snapshot['directory']/'sampling_results/results.pkl').is_file():
            raise ValueError('Missing sampled hyperedges')


def main(argv=None):
    """输入采样命令行参数，保存计划并只执行采样；全部成功返回0，否则返回1。"""
    args = parse_arguments(argv)
    plan = plan_experiments(args, collect_source_hashes(args.project_dir, inspect_runtime(args)))
    plan_path = args.output_dir / f"sampling_plan_{plan['plan_id']}.json"
    latest_path = args.output_dir / 'sampling_plan.json'
    print(f'N={args.N}, K={args.K}, D={args.orders}, seeds={args.sample_seeds}', flush=True)
    print(f"{len(plan['samples'])} sampled sequences; {len(plan['requests'])} inference/figure requests", flush=True)
    print(f'Sampling plan: {plan_path}', flush=True)
    if args.dry_run:
        print('Dry run only: no samples or output files were created.')
        return 0
    status_dir = args.output_dir / 'sampling_plans' / plan['plan_id']
    with job_lock(status_dir):
        write_json_atomic(plan_path, plan)
        write_json_atomic(latest_path, plan)
        completed, errors = execute_jobs(plan['samples'],
            lambda job: run_cached_job(args, 'samples', job, build_sampling_command, check_sampling_output),
            args.n_jobs, 'sample')
        write_json_atomic(status_dir/'status.json', dict(requested=len(plan['samples']), completed=len(completed), errors=errors))
    print(f"Sampling finished: {len(completed)}/{len(plan['samples'])}; plan: {plan_path}", flush=True)
    print(f'Next: python inference_time_multiseed.py --sample-plan "{plan_path}"', flush=True)
    return int(bool(errors))



if __name__ == '__main__':
    raise SystemExit(main())
