"""Finite-size W learning for the two school datasets.

The original class still runs initialization, BP and the outer EM loop.
For paired starts use one common paper-w group through the first E-step.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.special import logsumexp

from .loop_hypergraph_block_model_rust import loop_HypergraphBlockModel as OriginalModel
from .realdata_modes import MODES
from .update_w_finite_size import update_w_finite_size


LIMIT = 1.0 - 1e-12


def pair_counts(q):
    """Compute within-edge pair counts from soft cavity messages q of shape (m_d, d, K).

    Eq. (A20)  C^e_ab = (1/2) Σ_{i,j∈e, i≠j} q_{i→e}(a) q_{j→e}(b),  Σ_ab C^e_ab = d(d−1)/2.
    Sum T_ab = Σ_{i<j} q_{i→e}(a) q_{j→e}(b) using prefix sums, then
    set C^e = (T + Tᵀ)/2 to avoid cancellation when subtracting large terms.
    """
    prefix = np.cumsum(q[:, :-1, :], axis=1)
    T = prefix.swapaxes(1, 2) @ q[:, 1:, :]
    return 0.5 * (T + T.swapaxes(1, 2))


def responsibilities(C, p):
    """Sum the order-d pair responsibilities using the previous affinities.

    Eq. (A21)  Z_e = Σ_uv p^(d)_uv C^e_uv,  p^(d) = (c₀β_d/N) W_g.
    Eq. (A22)  ρ^e_ab = p^(d)_ab C^e_ab / Z_e,  R^(d)_ab = Σ_{e∈E^(d)} ρ^e_ab.
    The scale cancels within each edge. Each edge contributes one, so Σ_ab R^(d)_ab = m_d.
    Eq. (A23)  log Σ_ab W_ab C^e_ab ≥ Σ_ab ρ^e_ab log(W_ab C^e_ab / ρ^e_ab).
    For fixed ρ, only Σ_ab ρ^e_ab log W_ab depends on W.
    Normalize log(C) + log(p) with logsumexp to allow zero contributions from individual pairs.
    """
    if (np.any(p < 0) or not np.isfinite(p).all()
            or np.any(C < 0) or not np.isfinite(C).all()):
        raise ValueError("Invalid affinity or pair count in A22.")
    # Zero weights are legal, including on a single entry of a given edge.
    with np.errstate(divide="ignore"):
        log_weight = np.log(C) + np.log(p)
    log_Z = logsumexp(log_weight, axis=(1, 2), keepdims=True)
    if not np.isfinite(log_Z).all():
        bad = np.flatnonzero(~np.isfinite(log_Z.ravel()))
        raise ArithmeticError(f"No support under the old affinities for edges {bad[:5]}.")
    return np.exp(log_weight - log_Z).sum(axis=0)


def update_shared_p(R, n, hard, N, orders, previous):
    """Fit one p across orders using the pair counts in Eq. (A24) and the nonedge term in Eq. (A25).

    With H_a nodes assigned to a, Eq. (A24) gives B_ab = n_a n_b − δ_ab H_a/N².
    Use B_aa = H_a(H_a−1)/N² for H_a > 0 and the floored n_a² for empty communities.
    A_g = N² Σ_{d∈g} 1/[d(d−1)],  R_g = Σ_{d∈g} R^(d).
    Maximize L(p) = Σ_ab [R_g,ab log p_ab − A_g B_ab p_ab] without a mean constraint.
    For B_ab > 0, set p_ab = min(p_max, R_g,ab / (A_g B_ab)).
    If B_ab = 0, use the cap for positive R_g,ab and keep the old value otherwise.
    """
    exposure = N * N * sum(1 / (d * (d - 1)) for d in orders)
    pairs = np.outer(n, n)
    idx = np.diag_indices(len(n))
    h = np.rint(N * hard).astype(int)
    pairs[idx] = np.where(h > 0, h * (h - 1) / float(N * N), n * n)
    den = exposure * pairs
    r = R.sum(axis=0)
    x = np.full_like(r, LIMIT)
    np.divide(r, den, out=x, where=den > r / LIMIT)
    flat = (r == 0) & (den == 0)
    x[flat] = previous[flat]
    return (x + x.T) * 0.5


class InnerBPNotConverged(Exception):
    """This start already failed the strict training criterion."""


class loop_HypergraphBlockModel(OriginalModel):
    """Keep the original API and replace only the parameter updates."""

    def __init__(self, *args, mode='w-share', prior_floor=1e-4, **kwargs):
        super().__init__(*args, **kwargs)
        if mode not in MODES or self.affinity_update != 'paper-w' or self.share_beta_d:
            raise ValueError('Use paper-w initialization with separate empirical scales.')
        if not 0 < prior_floor < 1:
            raise ValueError('Prior floor must lie in (0,1).')
        self.mode = mode
        self.prior_floor = prior_floor
        self.init_id = None
        self.decoded_mass = None
        self.max_scale_error = 0.
        self.inner_check = None

    def updated_community_prior(self) -> np.ndarray:
        if self.init_id is None:
            # Check the first E-step before applying any model-specific update.
            self.init_id = hashlib.sha256(
                self.log_marginals.tobytes() + self.p.tobytes() + self.n.tobytes()
            ).hexdigest()
            if self.mode == 'w-differ':
                self.shared_hye_sizes = [[int(d)] for d in self.selected_hye_sizes]

        if self.inner_check is not None:
            patience, tol = self.inner_check
            recent = self.log_marginal_diff[-1][-patience:]
            if len(recent) < patience or not np.all(np.asarray(recent) <= tol):
                raise InnerBPNotConverged

        if self.mode == 'w-soft':
            # Soft assignments in Eqs. (A19) and (A24) use node marginals Q_ia = q_i(a).
            # n_a = Σ_i Q_ia/N. Subtract S_ab = Σ_i Q_ia Q_ib/N even for a ≠ b.
            q = np.exp(self.log_marginals - logsumexp(self.log_marginals, axis=1, keepdims=True))
            self.decoded_mass = (q.T @ q) / self.N
            return self.updated_community_prior_soft()

        # Eq. (A19)  σ̂_i = argmax_a q_i(a),  f_a = Σ_i 1{σ̂_i=a}/N.
        # EM sets n_a = max(f_a, η) / Σ_b max(f_b, η), with η = 1e-20 by default.
        # Eq. (A24) counts N δ_ab f_a self-pairs using assignments before applying the floor.
        self.decoded_mass = np.bincount(self.community_assignments(), minlength=self.K) / self.N
        if self.mode == 'w-floor':
            return np.maximum(self.decoded_mass, self.prior_floor)
        return super().updated_community_prior()

    def _pair_counts_for_order(self, d):
        msg = self.log_node_to_hye
        starts = msg.indptr[:-1][np.diff(msg.indptr) == d]
        positions = starts[:, None] + np.arange(d)
        logs = msg.data.T[positions]
        q = np.exp(logs - logsumexp(logs, axis=2, keepdims=True))
        return pair_counts(q)

    def updated_affinity_matrix_list(self, hypergraph, shared_idx: list[int]) -> None:
        if not shared_idx:
            return
        orders = [int(self.selected_hye_sizes[i]) for i in shared_idx]
        scales = np.asarray([self.layer_scale[d] for d in orders])
        if self.mode == 'w-original':
            # Eq. (A29)  W_ab = R_g,ab / (M_g n_a n_b),  M_g = Σ_{d∈g} m_d.
            # Eq. (A30) caps W_ab at p_max / max_{d∈g} s_d without renormalizing.
            super().updated_affinity_matrix_list(hypergraph, shared_idx)
        else:
            R = []
            for i, d in zip(shared_idx, orders):
                C = self._pair_counts_for_order(d)
                r = responsibilities(C, self.p[i])
                if not np.isclose(r.sum(), len(C), rtol=1e-11, atol=1e-12):
                    raise ArithmeticError('A22 responsibilities must sum to the layer edge count.')
                R.append(r)
            R = np.asarray(R)

            if self.mode == 'p-share':
                self.p[shared_idx] = update_shared_p(
                    R, self.n, self.decoded_mass, self.N, orders, self.p[shared_idx[0]]
                )
            else:
                W, _ = update_w_finite_size(
                    R.sum(axis=0), self.n, self.N, orders, self.layer_scale,
                    finite=self.mode != 'w-no-finite', decoded_mass=self.decoded_mass
                )
                # Eq. (F2)  p^(d) = s_d W_g and nᵀ W_g n = 1 imply nᵀ p^(d) n = s_d.
                # The solver already enforces the cap, so no further clipping is needed.
                self.p[shared_idx] = scales[:, None, None] * W

        matrices = self.p[shared_idx]
        if (not np.isfinite(matrices).all() or matrices.min() < 0
                or matrices.max() > LIMIT + np.finfo(float).eps
                or not np.allclose(matrices, matrices.swapaxes(1, 2))):
            raise ArithmeticError('Invalid affinity update.')
        error = float(np.max(np.abs((self.n @ matrices @ self.n) / scales - 1.0)))
        self.max_scale_error = max(self.max_scale_error, error)
        if self.mode not in ('w-original', 'p-share') and error > 1e-10:
            raise ArithmeticError('The fitted layer means differ from their targets.')
        for i, d in zip(shared_idx, orders):
            self.p_list[d] = self.p[i].copy()
        if self.log_marginals is not None:
            self.external_field = self.compute_external_field_list()
