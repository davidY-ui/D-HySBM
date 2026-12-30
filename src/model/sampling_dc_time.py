"""Sample temporal hypergraphs by retaining or redrawing labels and activities.

Each activity has population mean one. We leave sample and community means
unconstrained. Given labels and activities, the static sampler draws each
snapshot independently. Temporal inference is outside this module.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from src.model import sampling_dc as _static


def build_binary_activity_distribution(zeta=0., delta2=.8, delta3=.8, *, orders=(2, 3), deltas=None, activity_signs=None):
    """Build a joint distribution of binary activities for up to 16 orders.

    Parameters
    ----------
    zeta : float, default 0
        Correlation of the two signs X and Y, in [-1, 1]. The joint law
        P(X=x, Y=y) = (1 + zeta*x*y)/4 leaves both marginals unchanged.
    delta2, delta3 : float, default 0.8
        Activity amplitudes for orders 2 and 3, each in [0, 1).
        The two possible activities are 1 - delta and 1 + delta.
    orders : sequence of int, default (2, 3)
        Select 1 to 16 distinct orders >= 2. For three or more, set zeta=0.
    deltas : sequence of float or None
        One amplitude per order, e.g. [0.3, 0.8] for orders=[2, 5].
        Defaults to delta2 for pairs, delta3 for triples and 0.8 otherwise.
    activity_signs : sequence of int or None
        One sign (+1 or -1) per order for a shared binary draw. Set zeta=0.

    Returns
    -------
    support : dict[int, ndarray]
        Each array has shape (J,). The values support[d][j] across orders d
        form the activity vector of a node in joint state j.
    probabilities : ndarray of shape (J,)
        The shared draw gives two states. Otherwise use four states for one
        or two orders and 2**len(orders) equally likely states for more.

    Notes
    -----
    For three or more orders, signs are independent unless activity_signs
    is set. Each activity has mean one in the population. Sample means vary.
    """
    zeta = _static._real_scalar(zeta, "zeta", -1., 1.)
    delta2 = _static._real_scalar(delta2, "delta2", 0., 1.)
    delta3 = _static._real_scalar(delta3, "delta3", 0., 1.)
    if delta2 == 1 or delta3 == 1:
        raise ValueError("delta2 and delta3 must be strictly smaller than 1")
    try:
        orders = list(orders)
    except TypeError as exc:
        raise ValueError("orders must contain 1 to 16 distinct integer sizes >= 2") from exc
    if (not 1 <= len(orders) <= 16
            or any(isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer))
                   or d < 2 for d in orders) or len(set(orders)) != len(orders)):
        raise ValueError("orders must contain 1 to 16 distinct integer sizes >= 2")
    if deltas is None:
        deltas = [{2: delta2, 3: delta3}.get(d, .8) for d in orders]
    try:
        deltas = list(deltas)
    except TypeError as exc:
        raise ValueError("deltas must supply one amplitude per selected order") from exc
    if len(deltas) != len(orders):
        raise ValueError("deltas must supply one amplitude per selected order")
    deltas = [_static._real_scalar(value, "delta", 0., 1.) for value in deltas]
    if any(value == 1 for value in deltas):
        raise ValueError("All deltas must be strictly smaller than 1")
    if activity_signs is not None:
        try:
            directions = list(activity_signs)
        except TypeError as exc:
            raise ValueError("activity_signs must supply +1 or -1 per order") from exc
        if (len(directions) != len(orders) or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v not in (-1, 1)
            for v in directions)):
            raise ValueError("activity_signs must supply +1 or -1 per order")
        if zeta != 0:
            raise ValueError("zeta must be 0 when activity_signs is supplied")
        common = np.array([-1., 1.])
        return {int(d): 1 + delta * sign * common for d, delta, sign in zip(orders, deltas, directions)}, np.array([.5, .5])
    if len(orders) > 2:
        if zeta != 0:
            raise ValueError("zeta must be 0 for three or more independent orders")
        states = np.arange(1 << len(orders), dtype=np.uint32)
        signs = [2. * ((states >> (len(orders) - index - 1)) & 1) - 1.
                 for index in range(len(orders))]
        probabilities = np.full(len(states), 1. / len(states))
        return {int(d): 1 + delta * sign for d, delta, sign in zip(orders, deltas, signs)}, probabilities
    x = np.array([-1., -1., 1., 1.])
    y = np.array([-1., 1., -1., 1.])
    # Keep the original Y marginal for order 3 alone to reproduce seeded draws.
    signs = [y] if orders == [3] else [x, y]
    return {int(d): 1 + delta * sign for d, delta, sign in zip(orders, deltas, signs)}, (1 + zeta * x * y) / 4


def _check_probabilities(values, size, name):
    """Validate a probability vector and correct roundoff in its sum.

    Parameters
    ----------
    values : array_like of shape (size,)
        Finite, real, nonnegative probabilities. Zero entries are allowed.
    size : int
        Expected number of communities or joint activity states.
    name : str
        Argument name used in error messages, e.g. "n" or "activity_probabilities".

    Returns
    -------
    ndarray of shape (size,)
        Normalized floating-point probabilities. The input remains unchanged.

    Raises
    ------
    ValueError
        If the vector is invalid or its sum differs from one by more than 1e-10.
    """
    if not np.isrealobj(values):
        raise ValueError(f"{name} must contain real probabilities")
    values = np.asarray(values, dtype=float)
    if (values.shape != (size,) or not np.isfinite(values).all()
            or np.any(values < 0)
            or not np.isclose(values.sum(), 1., rtol=0., atol=1e-10)):
        raise ValueError(f"{name} must have length {size}, be nonnegative, and sum to one")
    # The sum is already within tolerance. Correct only the rounding error.
    return values / values.sum()


def _check_activity_distribution(support, probabilities):
    """Validate the joint activity distribution and arrange its states by row.

    Parameters
    ----------
    support : Mapping[int, array_like]
        Each order d >= 2 maps to J finite, nonnegative activities, which
        may exceed one. Index j in support[d][j] identifies the same
        joint state for every order.
    probabilities : array_like of shape (J,)
        Probability of each joint state, shared across orders.

    Returns
    -------
    orders : list[int]
        The D hyperedge orders in ascending order.
    values : ndarray of shape (J, D)
        Entry values[j, k] is the activity of order orders[k] in state j.
    probabilities : ndarray of shape (J,)
        State probabilities normalized by _check_probabilities.

    Notes
    -----
    The product probabilities @ values must give E[theta^(d)] = 1 for each
    order. Invalid inputs raise ValueError. This check leaves all activity
    values unchanged, so a finite sample can have a different mean.
    """
    if (not isinstance(support, Mapping) or not support
            or any(isinstance(d, (bool, np.bool_))
                   or not isinstance(d, (int, np.integer)) or d < 2 for d in support)):
        raise ValueError("activity_support must map integer orders >= 2 to joint-state values")
    # Sort the columns by order while preserving the joint states in each row.
    orders = sorted(int(d) for d in support)
    columns = []
    for d in orders:
        if not np.isrealobj(support[d]):
            raise ValueError(f"activity_support[{d}] must be real")
        values = np.asarray(support[d], dtype=float)
        if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
                or np.any(values < 0)):
            raise ValueError(f"activity_support[{d}] must be a finite nonnegative vector")
        if columns and values.shape != columns[0].shape:
            raise ValueError("All orders must use the same number of joint activity states")
        columns.append(values)
    probabilities = _check_probabilities(probabilities, len(columns[0]), "activity_probabilities")
    # Each of the J rows contains one complete activity vector.
    values = np.column_stack(columns)
    # Average over states to check the population mean of each order.
    if not np.allclose(probabilities @ values, 1., rtol=1e-10, atol=1e-12):
        raise ValueError("Each order's activity distribution must have population mean one")
    return orders, values, probabilities


def sample_node_trajectories(
    node_assignments, K, *, num_snapshots=2, eta=.6, r=.5,
    activity_support, activity_probabilities, n=None, seed=None, start_time=0,
):
    """Sample label and activity trajectories and generate a seed per snapshot.

    Parameters
    ----------
    node_assignments : integer array of shape (N,)
        Initial labels in 0, ..., K-1. Node indices stay fixed over time.
    K : positive int
        Number of communities, including any empty ones.
    num_snapshots : positive int, default 2
        Number T of snapshots.
    eta : float, default 0.6
        Retention probability in [0, 1]. A redraw from n may repeat the label.
    r : float, default 0.5
        Probability in [0, 1] of retaining the entire activity vector.
    activity_support : dict[int, array_like]
        Activities by order and state, as in _check_activity_distribution.
    activity_probabilities : array_like
        One probability for each joint activity state.
    n : array_like of shape (K,) or None
        Fixed prior for label redraws. None gives a uniform prior.
    seed : nonnegative int or None
        Master seed. With None, the returned seed records the new entropy.
    start_time : int, default 0
        First time index. Each subsequent snapshot advances by one.

    Returns
    -------
    dict
        times contains the T time indices and node_assignments contains
        labels of shape (T, N). Each theta[d] stores activities of the same
        shape for order d. The vector n is the fixed prior. The list
        edge_seeds contains one seed per snapshot for the static sampler.
        Pass seed back to this function to reproduce the trajectories.

    Notes
    -----
    Each node draws its initial joint state independently of other nodes and
    its label. Separate random streams for labels, activities and hyperedges
    preserve the first T snapshots when extending a run with the same seed.
    The input labels remain unchanged. This function samples no hyperedges.
    """
    labels = _static._labels(node_assignments).copy()
    K = _static._positive_integer(K, "K")
    T = _static._positive_integer(num_snapshots, "num_snapshots")
    eta = _static._real_scalar(eta, "eta", 0., 1.)
    r = _static._real_scalar(r, "r", 0., 1.)
    if labels.max() >= K:
        raise ValueError("K must cover every initial community label")
    if isinstance(start_time, (bool, np.bool_)) or not isinstance(start_time, (int, np.integer)):
        raise ValueError("start_time must be an integer")
    if seed is not None and (isinstance(seed, (bool, np.bool_))
                             or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("seed must be a nonnegative integer or None")
    prior = np.full(K, 1. / K) if n is None else _check_probabilities(n, K, "n")
    orders, values, probabilities = _check_activity_distribution(activity_support, activity_probabilities)
    sequence = np.random.SeedSequence(None if seed is None else int(seed))
    # Isolate label draws from changes to the activity or hyperedge sampler.
    label_seed, activity_seed, edge_seed = sequence.spawn(3)
    label_rng = np.random.default_rng(label_seed)
    activity_rng = np.random.default_rng(activity_seed)
    edge_seeds = [int(child.generate_state(1, dtype=np.uint64)[0])
                  for child in edge_seed.spawn(T)]
    N = labels.size
    # Draw one state per node to select its activities across all orders.
    states = activity_rng.choice(len(probabilities), size=N, p=probabilities)
    label_history = np.empty((T, N), dtype=np.int64)
    theta = {d: np.empty((T, N), dtype=float) for d in orders}
    for step in range(T):
        if step:
            redraw_labels = label_rng.random(N) >= eta
            labels[redraw_labels] = label_rng.choice(K, size=redraw_labels.sum(), p=prior)
            # A single redraw mask updates all orders of each selected node.
            redraw_activity = activity_rng.random(N) >= r
            states[redraw_activity] = activity_rng.choice(
                len(probabilities), size=redraw_activity.sum(), p=probabilities,
            )
        # Copy the current labels into the history before updating them again.
        label_history[step] = labels
        for column, d in enumerate(orders):
            theta[d][step] = values[states, column]
    return dict(
        times=np.arange(T, dtype=np.int64) + int(start_time),
        node_assignments=label_history, theta=theta, n=prior.copy(),
        edge_seeds=edge_seeds, seed=int(sequence.entropy),
    )


def sample_temporal_hypergraphs(
    p, selected_hye_sizes, node_assignments, allow_repeated=False, seed=None,
    block_size=None, *, num_snapshots=2, eta=.6, r=.5,
    activity_support, activity_probabilities, n=None, start_time=0,
    max_hyperedges=1_000_000, max_compositions=100_000, count_method="exact",
):
    """Sample node trajectories, then draw hyperedges for each snapshot.

    Parameters
    ----------
    p : dict[int, ndarray]
        Symmetric nonnegative affinity matrices of shape (K, K) by order.
        Use p[d] = c[d]/N here. The command line takes unscaled means cbar_d.
    selected_hye_sizes : sequence of int
        Distinct orders in [2, N] matching the keys of p and activity_support.
    node_assignments : integer array of shape (N,)
        Initial labels. Matrix dimensions determine K, allowing empty groups.
    allow_repeated : bool, default False
        Use Bernoulli edges for False and Poisson multiplicities for True.
        This option controls repeated edges within each snapshot.
        The count_method argument controls approximations to the count law.
    seed : nonnegative int or None
        Master seed for reproducing the entire sequence.
    block_size : positive int or None
        Legacy argument. The static sampler warns and ignores positive values.
    num_snapshots : positive int, default 2
        Number T of snapshots.
    eta, r : float in [0, 1]
        Retention probabilities for labels and activity vectors, respectively.
    activity_support : dict[int, array_like]
        Activities by order and joint state. Each order has population mean one.
    activity_probabilities : array_like
        One probability per joint state, shared across all orders.
    n : array_like of shape (K,) or None
        Fixed prior for label redraws. None gives a uniform prior.
    start_time : int, default 0
        Time index of the first snapshot.
    max_hyperedges, max_compositions : positive int or None
        Caps on hyperedges per snapshot and estimated type compositions per
        order. None disables the corresponding cap. Exceeding it raises an error.
    count_method : {"exact", "approx"}, default "exact"
        Use the exact or approximate count distribution for each type stratum.

    Returns
    -------
    dict
        All fields from sample_node_trajectories plus hypergraphs, a sequence
        of T edge lists. Each hypergraphs[t] is a list of node tuples for
        the snapshot at times[t].

    Notes
    -----
    Given labels and activities, snapshots are independent. An edge may recur
    across snapshots. The caller can save the result with save_temporal_sample.
    """
    labels = _static._labels(node_assignments)
    try:
        orders = list(selected_hye_sizes)
    except TypeError as exc:
        raise ValueError("selected_hye_sizes must be an iterable of integer orders") from exc
    # Use unit activities only for validation by the static sampler.
    if any(isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) for d in orders):
        raise ValueError("selected_hye_sizes must contain integer orders")
    _, orders, affinities, _ = _static._validate_inputs(
        p, orders, labels, {d: np.ones(labels.size) for d in orders},
    )
    law_orders, _, _ = _check_activity_distribution(activity_support, activity_probabilities)
    if set(law_orders) != set(orders):
        raise ValueError("activity_support must cover exactly the selected hyperedge sizes")
    # Matrix dimensions count even communities absent from the initial labels.
    K = affinities[orders[0]].shape[0]
    result = sample_node_trajectories(
        labels, K, num_snapshots=num_snapshots, eta=eta, r=r,
        activity_support=activity_support, activity_probabilities=activity_probabilities,
        n=n, seed=seed, start_time=start_time,
    )
    # Give each call to the static sampler its own independent snapshot seed.
    result["hypergraphs"] = [
        _static.explicit_sampling_loop(
            affinities, orders, result["node_assignments"][step],
            allow_repeated, edge_seed, block_size, model="dchsbm",
            theta={d: result["theta"][d][step] for d in orders},
            max_hyperedges=max_hyperedges, max_compositions=max_compositions,
            count_method=count_method,
        )
        for step, edge_seed in enumerate(result["edge_seeds"])
    ]
    return result


# Keep the original names as aliases for existing callers.
binary_activity_law = build_binary_activity_distribution
explicit_sampling_time = sample_temporal_hypergraphs
