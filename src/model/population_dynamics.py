"""Population dynamics for Appendix D, K=4, D={2,3}, kbar_h=8."""

import tempfile
import subprocess
from contextlib import contextmanager
from functools import partial
from statistics import mean

import numpy as np


def sample_child(population, labels, rng):
    """Draw a new orientation from P(q | b) = 4 q_b P(q) for every child."""
    n = len(labels)
    q = population[rng.integers(len(population), size=n)]

    # Draw index j with probability q[j], put q[j] at the true label, and shuffle the other three.
    truth = (rng.random((n, 1)) >= q[:, :3].cumsum(axis=1)).sum(axis=1)
    order = np.empty((n, 4), dtype=int)
    order[:, 0] = 0
    order[:, 1:] = 1 + rng.random((n, 3)).argsort(axis=1)
    order ^= truth[:, None]
    rows = np.arange(n)
    order[rows, labels], order[:, 0] = order[:, 0].copy(), order[rows, labels]
    return q[rows[:, None], order]


def population_step(population, x, eps, r, rng):
    """One synchronous update from Appendix D. By symmetry, fix the root label to 0.

    Eq. (D1)  Φ₂(j;q)=1−λ₂+Kλ₂q_j, Φ₃(j;q,s)=3(1−λ₃)+Kλ₃(q_j+s_j+qᵀs).
    Eq. (D5)  H_j=∏_{i=1}^{Z₂} Φ₂(j;q_i) ∏_{m=1}^{Z₃} Φ₃(j;q_m,s_m), q′_j=H_j/Σ_k H_k.
    Sum log factors and subtract the row maximum before normalization.
    """
    size = len(population)
    lam2 = (1.0 - eps) / (1.0 + 3.0 * eps)
    lam3 = (1.0 - eps**r) / (1.0 + 3.0 * eps**r)
    log_h = np.zeros((size, 4))

    # Eq. (D4)  Z₂ ~ Poisson(16/(x+2)), Z₃ ~ Poisson(8x/(x+2)) independently.
    for d, mu in ((2, 16.0 / (2 + x)), (3, 8.0 * x / (2 + x))):
        root = np.repeat(np.arange(size), rng.poisson(mu, size))
        n = len(root)
        b = rng.integers(4, size=n)

        if d == 2:
            # Eq. (D3)  K₂(b|a)=(1−λ₂)/K + λ₂δ_ab.
            b[rng.random(n) < lam2] = 0
            q = sample_child(population, b, rng)
            factor = 1.0 - lam2 + 4.0 * lam2 * q
        else:
            # Eq. (D3)  K₃(b,c|a)=(1−λ₃)/K² + λ₃(δ_ab+δ_ac+δ_bc)/(3K).
            # Draw b and c jointly using the three equality events 0b, 0c, and bc.
            c = rng.integers(4, size=n)
            u = 3.0 * rng.random(n)
            b[u < lam3] = 0
            c[(lam3 <= u) & (u < 2 * lam3)] = 0
            same = (2 * lam3 <= u) & (u < 3 * lam3)
            c[same] = b[same]

            q = sample_child(population, b, rng)
            s = sample_child(population, c, rng)
            inner = (q * s).sum(axis=1, keepdims=True)
            factor = 3.0 * (1.0 - lam3) + 4.0 * lam3 * (q + s + inner)

        for a in range(4):
            log_h[:, a] += np.bincount(
                root, weights=np.log(factor[:, a]), minlength=size,
            )

    h = np.exp(log_h - log_h.max(axis=1, keepdims=True))
    return h / h.sum(axis=1, keepdims=True)


def run_population_cpu(x, eps, r, seed, strength, size, steps, every=20):
    """Readable NumPy implementation for short runs and independent checks."""
    rng = np.random.default_rng(seed)
    population = np.full((size, 4), (1.0 - strength) / 4.0)
    population[:, 0] += strength
    records = []

    for t in range(1, steps + 1):
        population = population_step(population, x, eps, r, rng)
        if t % every != 0 and t != steps:
            continue

        best = population.max(axis=1)
        ties = (population == best[:, None]).sum(axis=1)
        hit = (population[:, 0] == best) / ties
        m = 4.0 / 3.0 * np.square(population - 0.25).sum(axis=1).mean()
        Q = (4.0 * best.mean() - 1.0) / 3.0
        direct_Q = (4.0 * hit.mean() - 1.0) / 3.0
        records.append((t, float(m), float(Q), float(direct_Q)))

    return records


def run_population_cuda(process, x, eps, r, seed, strength, size, steps, every=20):
    """Use one persistent CUDA process for the entire parameter scan."""
    if size < 128 or size % 128:
        raise ValueError("CUDA requires a positive multiple of 128 particles.")

    print(
        seed, size, steps, every, seed, x, eps, r, strength,
        file=process.stdin, flush=True,
    )
    records = []
    while True:
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f"CUDA worker stopped at seed={seed}. Check the GPU and driver, or use --backend cpu.")
        job, t, m, Q, _, direct_Q = line.strip().split(",")
        if int(job) != seed:
            raise RuntimeError("Unexpected job identifier from CUDA.")
        records.append((int(t), float(m), float(Q), float(direct_Q)))
        if int(t) == steps:
            return records


@contextmanager
def population_backend(backend="cpu", cuda_arch="native"):
    """Use NumPy by default. Compile one local CUDA worker per scan on request."""
    if backend == "cpu":
        yield run_population_cpu
        return
    if backend != "cuda":
        raise ValueError("Choose 'cpu' or 'cuda' for the backend.")

    # CUDA is optional. Never launch an executable provided in the source tree.
    from .build_population_dynamics import build_population_dynamics

    with tempfile.TemporaryDirectory(prefix="dhysbm-pd-") as folder:
        exe = build_population_dynamics(folder, arch=cuda_arch)
        with subprocess.Popen(
            [str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="ascii",
        ) as process:
            try:
                yield partial(run_population_cuda, process)
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                raise
            finally:
                process.stdin.close()
            if process.wait():
                raise RuntimeError("The CUDA worker exited with an error.")


def summarize_population(records, steps):
    """Compare 60–80% and 80–100% windows. Never use Q=0.1 to decide."""
    previous = [row[1] for row in records if 0.6 * steps < row[0] <= 0.8 * steps]
    tail = [row for row in records if row[0] > 0.8 * steps]
    if not previous or not tail:
        raise ValueError("Increase the number of iterations or shorten the recording interval.")
    m = mean(row[1] for row in tail)
    ratio = m / max(mean(previous), 1e-32)

    if m > 1e-3 and 0.67 < ratio < 1.5:
        state = "positive_plateau"
    elif m < 1e-7 and ratio < 0.2:
        state = "decaying"
    elif max(row[1] for row in tail) < 1e-24:
        state = "vanished"
    else:
        state = "unresolved"

    return {
        "m": m,
        "tail_ratio": ratio,
        "Q": mean(row[2] for row in tail),
        "direct_Q": mean(row[3] for row in tail),
        "state": state,
    }
