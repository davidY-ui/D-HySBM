"""Numerical helpers for sparse log probabilities, hyperedge affinities, and signal compensation."""

from __future__ import annotations

import itertools

import numpy as np
from scipy import sparse, special

LN_PI = np.log(np.pi)


def sparse_reduce_lse(
    *args: sparse.csc_array | sparse.csr_array,
) -> sparse.csc_array | sparse.csr_array:
    """Perform the elementwise log-sum-exp operation on a sequence of sparse arrays.
    The arrays are assumed to have all the same pattern of non-zero entries, and to have
    sorted indices.
    """
    data = np.stack([mat.data for mat in args], axis=1)
    lse_vals = special.logsumexp(data, axis=1)

    lse_mat = args[0].copy()
    lse_mat.data = lse_vals
    return lse_mat


def log_binomial_coefficient(a: int, b: int, allow_approx: bool = True) -> float:
    """Logarithm of the binomial coefficient of a over b.

    Parameters
    ----------
    a: integer value
    b: integer value
    allow_approx: allow numerical approximation for factorials of large numbers.

    Returns
    -------
    The logarithm of the binomial coefficient of a over b.
    """
    if a == b or b == 0:
        return 0.0
    if a < b:
        raise ValueError(
            "The binomial coefficient is not defined for a smaller than b."
        )

    if not allow_approx or a - b < 5:
        log_numerator = np.sum(np.log(np.arange(a - b + 1, a + 1)))
        log_denominator = log_factorial(b)
    else:
        log_numerator = approx_log_factorial(a)
        if b > 5:
            log_denominator = approx_log_factorial(a - b) + approx_log_factorial(b)
        else:
            log_denominator = approx_log_factorial(a - b) + log_factorial(b)
    return log_numerator - log_denominator


def approx_log_factorial(a: int | float) -> float:
    r"""Compute :math::`\log(a!)` utilizing a Ramanujan approximation, see
    https://math.stackexchange.com/questions/152342/ramanujans-approximation-to-factorial

    Parameters
    ----------
    a: positive float or integer value

    Returns
    -------
    The approximate value of :math::`log(a!)`.
    """
    if a == 0 or a == 1:
        return 0
    if a == 2:
        return np.log(a)

    m = a * (1 + 4 * a * (1 + 2 * a))
    return a * np.log(a) - a + 0.5 * (1 / 3 * np.log(1 / 30 + m) + LN_PI)


def log_factorial(a: int | float) -> float:
    """Compute :math::`log(a!)`.

    Parameters
    ----------
    a: positive float or integer value

    Returns
    -------
    The value of :math::`log(a!)`.
    """
    if a == 0:
        return 0.0

    return np.sum(np.log(np.arange(1, a + 1)))


def hyperedge_pi(hye_comm_counts: list[int], p: np.ndarray) -> float:
    r"""Compute the value of :math::`\pi_e` for a hyperedge :math::`e`.
    The value is defined as:
    .. math::
        \pi_e := \sum_{i < j \in e} \p_{t_i t_j}

    where p is the affinity matrix and :math::`t_i` the community assignment of node i.

    Parameters
    ----------
    hye_comm_counts: a list of length K, where K is the number of communities. Every
        entry a of the list contains the number of nodes in the hyperedge belonging to
        community a.
    p: symmetric affinity matrix of probabilities in [0, 1].

    Returns
    -------
    The value of :math::`\pi_e`.
    """
    prob = 0
    for a, b in itertools.combinations(range(len(hye_comm_counts)), 2):
        prob += p[a, b] * hye_comm_counts[a] * hye_comm_counts[b]

    for a, count in enumerate(hye_comm_counts):
        prob += p[a, a] * count * (count - 1) / 2

    return prob


# Signal compensation at fixed mean hyperedge incidence.
def fixed_budget_beta(d, x, c0, kbar_h):
    d = int(d)
    x = float(x)
    c0 = float(c0)
    kbar_h = float(kbar_h)

    if d <= 2:
        raise ValueError("d 必须满足 d >= 3")
    if x < 0:
        raise ValueError("x 必须非负")
    if c0 <= 0 or kbar_h <= 0:
        raise ValueError("c0 和 kbar_h 必须为正")

    # Fix the mean incident-hyperedge budget while setting beta_d / beta_2 = x.
    beta_2 = (kbar_h / c0) / (1.0 + x / (d - 1.0))
    beta_d = x * beta_2

    return {2: beta_2, d: beta_d}


def lambda_signal(eps, K):
    eps = float(eps)
    K = int(K)
    return (1.0 - eps) / (1.0 + (K - 1.0) * eps)


def growth_signal_compensation(eps, d, x, r, K, kbar_h):
    eps = float(eps)
    d = int(d)
    x = float(x)
    r = float(r)
    K = int(K)
    kbar_h = float(kbar_h)

    if not (0.0 <= eps <= 1.0):
        raise ValueError("eps 必须位于 [0,1]")
    if r <= 0:
        raise ValueError("r 必须为正")

    chi_d = 2.0 / (d * (d - 1.0))
    lam2 = lambda_signal(eps, K)
    lamd = lambda_signal(eps ** r, K)

    return (
        kbar_h
        / (1.0 + x / (d - 1.0))
        * (lam2**2 + x * chi_d**2 * lamd**2)
    )


def compute_epsilon_c_signal(d, x, r, K=4, kbar_h=8.0, tol=1e-12):
    g0 = growth_signal_compensation(
        eps=0.0,
        d=d,
        x=x,
        r=r,
        K=K,
        kbar_h=kbar_h,
    )

    if g0 <= 1.0:
        return 0.0

    lo = 0.0
    hi = 1.0 - 1e-14

    for _ in range(200):
        mid = 0.5 * (lo + hi)

        gmid = growth_signal_compensation(
            eps=mid,
            d=d,
            x=x,
            r=r,
            K=K,
            kbar_h=kbar_h,
        )

        if gmid > 1.0:
            lo = mid
        else:
            hi = mid

        if hi - lo < tol:
            break

    return 0.5 * (lo + hi)


def compute_r_star(d, K, kbar_h):
    d = int(d)
    K = int(K)
    kbar_h = float(kbar_h)

    if kbar_h <= 1.0:
        return {
            "exists": False,
            "r_star": np.inf,
            "eps0": 0.0,
            "lambda_d_star": np.inf,
            "z_star": np.nan,
            "boundary": d**2 * (d - 1.0) / 4.0,
        }

    boundary = d**2 * (d - 1.0) / 4.0
    sqrt_k = np.sqrt(kbar_h)

    eps0 = (
        (sqrt_k - 1.0)
        / (sqrt_k + K - 1.0)
    )

    lambda_d_star = (
        d
        * np.sqrt(d - 1.0)
        / (2.0 * sqrt_k)
    )

    if not (kbar_h > boundary) or lambda_d_star >= 1.0:
        return {
            "exists": False,
            "r_star": np.inf,
            "eps0": float(eps0),
            "lambda_d_star": float(lambda_d_star),
            "z_star": 0.0 if np.isclose(lambda_d_star, 1.0) else np.nan,
            "boundary": float(boundary),
        }

    z_star = (
        (1.0 - lambda_d_star)
        / (1.0 + (K - 1.0) * lambda_d_star)
    )

    r_star = (
        np.log(z_star)
        / np.log(eps0)
    )

    return {
        "exists": True,
        "r_star": float(r_star),
        "eps0": float(eps0),
        "lambda_d_star": float(lambda_d_star),
        "z_star": float(z_star),
        "boundary": float(boundary),
    }
