"""Update W with a finite-size correction for each group g of orders.
Keep the community prior n and empirical layer scales s_d fixed.
"""

import numpy as np


def update_w_finite_size(R, n, N, orders, layer_scale, p_limit=1.0 - 1e-12,
                         *, finite=True, decoded_mass=None):
    """Return W_g and the normalization multiplier Λ_g.

    The sums over d run over the orders in group g. Indices a and b denote
    communities.

    Eq. (A22)  R_ab = Σ_d Σ_{e∈E^(d)} ρ^e_ab, M_g = Σ_ab R_ab = Σ_d m_d.
    Eq. (A24)  Under hard assignments, the number of ordered pairs of distinct
               nodes in communities a and b is N²n_a n_b − Nδ_ab n_a.

    Let b_ab = n_a n_b and S_ab = δ_ab n_a. If the prior has a lower bound,
    use the hard assignment frequencies f before applying that bound, so
    S_ab = δ_ab f_a. For soft assignments, use S = QᵀQ/N. Set S = 0 when
    finite=False.

    χ_d = 2/[d(d−1)], s_d = c₀β_d/N, τ_g = (c₀/2) Σ_d β_d χ_d.
    Eq. (A25)  L_g = Σ_ab [R_ab log W_ab − Nτ_g (b_ab − S_ab/N) W_ab].
    Eq. (A26)  At an interior optimum, R_ab/W_ab − Λ_g b_ab + τ_g S_ab = 0.
    Eq. (A27)  W_ab = R_ab / (Λ_g b_ab − τ_g S_ab).
    Eq. (A28)  For the original hard assignments, the interior solution
               satisfies Λ_g = M_g + τ_g Σ_a n_a W_aa.

    Enforce the upper bound U = p_max / max_d s_d from Eq. (A30) together
    with normalization, so 0 ≤ W_ab ≤ U and Σ_ab b_ab W_ab = 1.
    Eq. (A28) need not hold when the upper bound is active.
    Without the self-pair correction and with an inactive upper bound,
    Eq. (A29) gives W_ab = R_ab/(M_g b_ab).
    """
    n = np.asarray(n, dtype=float)
    R = np.asarray(R, dtype=float)
    orders = tuple(orders)
    if (n.ndim != 1 or not np.all(np.isfinite(n)) or np.any(n <= 0)
            or abs(n.sum() - 1.0) > 1e-13 or not np.isfinite(N) or N <= 0):
        raise ValueError("Expected positive n summing to one and positive N.")
    if (R.shape != (n.size, n.size) or not np.all(np.isfinite(R))
            or np.any(R < 0) or not np.allclose(R, R.T, rtol=1e-10, atol=1e-13)):
        raise ValueError("R must be finite, symmetric and nonnegative.")
    if not orders or len(set(orders)) != len(orders) or min(orders) < 2:
        raise ValueError("Use distinct hyperedge sizes d >= 2.")
    R = (R + R.T) / 2
    M = R.sum()
    if not np.isfinite(M) or M <= 0:
        raise ValueError("Use a group with at least one observed edge.")
    scales = np.array([layer_scale[d] for d in orders], dtype=float)
    if (not 0 < p_limit < 1 or not np.all(np.isfinite(scales))
            or np.any(scales <= 0) or scales.max() > p_limit):
        raise ValueError("Each scale must be in (0, p_limit] for feasibility.")
    U = p_limit / scales.max()
    if U == 1.0:
        return np.ones_like(R), 0.0

    # Substituting s_d = c₀β_d/N gives τ_g = N Σ_d s_d/[d(d−1)].
    tau = N * sum(s / (d * (d - 1)) for d, s in zip(orders, scales))
    b = np.outer(n, n)
    r = R / M
    if not finite:
        h = np.zeros_like(R)
    else:
        if decoded_mass is None:
            diag = (tau / M) / n
        else:
            raw = np.asarray(decoded_mass, dtype=float)
            if (raw.shape not in (n.shape, b.shape) or not np.isfinite(raw).all()
                    or np.any(raw < 0) or not np.isclose(raw.sum(), 1.0)):
                raise ValueError("Invalid pre-floor membership fractions.")
            if raw.ndim == 1:
                diag = (tau / M) * (raw / n) / n
            else:
                if not np.allclose(raw, raw.T):
                    raise ValueError("Self-pair matrix must be symmetric.")
                diag = (tau / M) * (raw / b)
        h = np.diag(diag) if diag.ndim == 1 else diag
    threshold = r / U

    # Scale Eq. (A27) by M_g. Set r = R/M_g and h_ab = τ_g S_ab/(M_g b_ab).
    # Represent Λ_g/M_g as a breakpoint (base) plus an increment (step)
    # to prevent very small denominators from rounding to zero.
    def evaluate(base, step):
        # D_ab = (Λ_g b_ab − τ_g S_ab)/M_g.
        # Evaluate r_ab/D_ab only where D_ab > r_ab/U.
        # Keep the other entries at U for now. Handle r_ab = D_ab = 0 below.
        D = b * ((base - h) + step)
        W = np.full_like(R, U)
        np.divide(r, D, out=W, where=D > threshold)
        return W, float(np.sum(b * W))

    # When r_ab = D_ab = 0, any W_ab in [0, U] is optimal for this term.
    # Choose the tied entries so that the weighted sum nᵀ W n equals one.
    for base in np.unique(h)[::-1]:
        W, mass = evaluate(base, 0.0)
        if mass < 1.0:
            continue
        tied = (r == 0.0) & (h == base)
        if tied.any():
            W[tied] = 0.0
            remaining = 1.0 - float(np.sum(b * W))
            if remaining >= 0.0:
                W[tied] = min(U, remaining / b[tied].sum())
                return W, float(M * base)
        elif mass == 1.0:
            return W, float(M * base)
        break
    else:
        raise ArithmeticError("Could not bracket the normalization multiplier.")

    # F(Λ_g) = Σ_ab b_ab W_ab(Λ_g) is nonincreasing in Λ_g.
    # Use bisection to solve F(Λ_g) = 1.
    lo, hi = 0.0, 1.0 + (h.max() - base)
    for _ in range(1100):  # allow very small positive responsibilities
        step = (lo + hi) * 0.5
        W, mass = evaluate(base, step)
        if abs(mass - 1.0) <= 2e-14:
            return W, float(M * (base + step))
        if step == lo or step == hi:
            break
        if mass > 1.0:
            lo = step
        else:
            hi = step
    raise ArithmeticError(f"Normalization residual {mass - 1.0:.3g} exceeds tolerance.")
