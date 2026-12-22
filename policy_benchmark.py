"""Compare fixed policies with independent NSGA-II searches on the same waste flow.

All inputs are supplied in memory. The four performance columns are net emissions,
net cost, net energy output and resource output, each per tonne of feed.
"""

import numpy as np


# Three controls, followed by conditional allocations for eight sorted fractions.
_GROUPS = (slice(3, 10), slice(10, 12), slice(12, 14), slice(14, 17),
           slice(17, 20), slice(20, 23), slice(23, 26), slice(26, 29))
_DIRECTION = np.array([1., 1., -1., -1.])
_EPS = 1e-8


def route_shares(actions, composition, burn_fraction):
    """Map decisions to mass shares in the same order as the route coefficients.

    The first controls are collection, sorting and residual incineration. The
    conditional blocks follow food, glass, metal, paper, plastic, rubber, wood
    and yard waste. The final component is other waste. Routes start with open
    burning, dumping, residual incineration and landfill, then follow the
    conditional blocks and end with other waste sent to landfill.
    """
    x = np.atleast_2d(np.asarray(actions, dtype=float))
    feed = np.asarray(composition, dtype=float)
    if x.ndim != 2 or x.shape[1] != 29 or not np.isfinite(x).all():
        raise ValueError("Expected finite rows of 29 decisions")
    if np.any((x < 0) | (x > 1)) or not 0 <= burn_fraction <= 1:
        raise ValueError("Shares must be in the unit interval")
    if feed.shape != (9,) or np.any(feed < 0) or not np.isclose(feed.sum(), 1, atol=1e-6, rtol=0):
        raise ValueError("Expected nine composition fractions summing to one")

    flow = np.empty((len(x), 31))
    collected, sorting, incineration = x[:, :3].T
    flow[:, :2] = (1 - collected[:, None]) * np.array([burn_fraction, 1 - burn_fraction])
    residual = collected * (1 - sorting)
    flow[:, 2] = residual * incineration
    flow[:, 3] = residual * (1 - incineration)
    sorted_mass = collected * sorting
    for index, block in enumerate(_GROUPS):
        shares = x[:, block]
        if not np.allclose(shares.sum(1), 1, atol=1e-6, rtol=0):
            raise ValueError("Each conditional allocation must sum to one")
        target = slice(block.start + 1, block.stop + 1)
        flow[:, target] = (sorted_mass * feed[index])[:, None] * shares
    flow[:, -1] = sorted_mass * feed[-1]
    if not np.allclose(flow.sum(1), 1., atol=1e-6, rtol=0):
        raise ArithmeticError("Unbalanced routing")
    return flow


def _preferences(x, composition):
    """Terminal policy diagnostics, excluded from the four-objective search."""
    shares = np.array(composition, dtype=np.float32, copy=True)
    shares /= shares.sum()
    bio = x[:, 0] * (x[:, 1] * x[:, 5:9].sum(1) + x[:, 26])
    sorted_burn = x[:, [3, 15, 18, 21, 24, 27]] @ shares[[0, 3, 4, 5, 6, 7]].astype(float)
    burn = x[:, 0] * ((1 - x[:, 1]) * x[:, 2] + x[:, 1] * sorted_burn)
    return np.column_stack((bio, burn))


def _dominates(left, right):
    """Row-by-column dominance for minimized objectives, with relative tolerance."""
    weak = np.ones((len(left), len(right)), dtype=bool)
    strict = np.zeros_like(weak)
    for a, b in zip(left.T, right.T):
        tol = _EPS * np.maximum(1., np.maximum(abs(a[:, None]), abs(b)))
        gap = a[:, None] - b
        weak &= gap <= tol
        strict |= gap < -tol
    return weak & strict


def _front_mask(cost):
    """Check the full archive, including discarded proposals, in bounded memory.

    A candidate box can be skipped if even its best corner cannot dominate the
    target. This avoids assuming transitivity under the pairwise tolerance.
    """
    keep = np.ones(len(cost), dtype=bool)

    def visit(rows, targets, depth):
        if not len(targets):
            return
        corner = cost[rows].min(axis=0, keepdims=True)
        targets = targets[_dominates(corner, cost[targets])[0]]
        if not len(targets):
            return
        if len(rows) <= 32:
            for start in range(0, len(targets), 2048):
                block = targets[start:start + 2048]
                keep[block] = ~_dominates(cost[rows], cost[block]).any(axis=0)
            return
        mid = len(rows) // 2
        order = np.argpartition(cost[rows, depth % cost.shape[1]], mid)
        visit(rows[order[:mid]], targets, depth + 1)
        visit(rows[order[mid:]], targets[keep[targets]], depth + 1)

    indices = np.arange(len(cost))
    visit(indices, indices, 0)
    return keep


def _crowding(points):
    if len(points) <= 2:
        return np.full(len(points), np.inf)
    distance = np.zeros(len(points))
    for column in points.T:
        order = np.argsort(column, kind="stable")
        values = column[order]
        span = values[-1] - values[0]
        if span > 0:
            distance[order[[0, -1]]] = np.inf
            distance[order[1:-1]] += (values[2:] - values[:-2]) / span
    return distance


def _fitness(values):
    cost = values * _DIRECTION
    beats = _dominates(cost, cost)
    remaining = beats.sum(axis=0)
    ranks = np.empty(len(values), dtype=int)
    distances = np.empty(len(values))
    level = 0
    while np.any(remaining >= 0):
        front = np.flatnonzero(remaining == 0)
        if not len(front):
            raise ArithmeticError("Dominance cycle within the numerical tolerance")
        ranks[front] = level
        distances[front] = _crowding(cost[front])
        remaining -= beats[front].sum(axis=0)
        remaining[front] = -1
        level += 1
    return ranks, distances


def _initial(rng, size):
    blocks = [rng.random((size, 3))]
    for block in _GROUPS:
        blocks.append(rng.dirichlet(np.ones(block.stop - block.start), size))
    return np.hstack(blocks)


def _repair(x):
    """Clip independent controls and project each allocation onto its simplex."""
    x[:, :3] = np.clip(x[:, :3], 0., 1.)
    for block in _GROUPS:
        group = x[:, block]
        ordered = np.sort(group, axis=1)[:, ::-1]
        shift = (ordered.cumsum(1) - 1) / np.arange(1, group.shape[1] + 1)
        active = (ordered > shift).sum(1) - 1
        group[:] = np.maximum(0., group - shift[np.arange(len(x)), active, None])
        group /= group.sum(axis=1, keepdims=True)
    return x


def _offspring(x, rank, distance, rng):
    """Binary tournaments, simulated binary crossover and polynomial mutation."""
    size = len(x)
    a, b = rng.integers(0, size, size=(2, size))
    tie = (distance[a] == distance[b]) & (rng.random(size) < .5)
    prefer = (rank[a] == rank[b]) & ((distance[a] > distance[b]) | tie)
    parents = x[np.where((rank[a] < rank[b]) | prefer, a, b)]
    p, q = parents[::2], parents[1::2]
    cross = (rng.random((size // 2, 1)) < .9) & (rng.random(p.shape) < .5)
    u = rng.random(p.shape)
    beta = np.where(u <= .5, (2 * u) ** (1 / 16), (1 / (2 * (1 - u))) ** (1 / 16))
    beta = np.where(cross, beta * np.where(rng.random(p.shape) < .5, 1., -1.), 1.)
    delta = .5 * beta * (p - q)
    middle = .5 * (p + q)
    children = np.concatenate([middle + delta, middle - delta])
    mutate = rng.random(children.shape) < 1 / children.shape[1]
    v = rng.random(mutate.sum())
    children[mutate] += np.where(v < .5, (2 * v) ** (1 / 21) - 1, 1 - (2 * (1 - v)) ** (1 / 21))
    return _repair(children)


def _survivors(x, values, size, rng):
    """Prefer distinct decision vectors when selecting parents and offspring."""
    unique = np.unique(x, axis=0, return_index=True)[1]
    if len(unique) < size:
        others = np.setdiff1d(np.arange(len(x)), unique)
        unique = np.r_[unique, rng.choice(others, size - len(unique), replace=False)]
    unique = rng.permutation(unique)
    rank, distance = _fitness(values[unique])
    return unique[np.lexsort((-distance, rank))[:size]]


def _search(seed, size, evaluate):
    rng = np.random.default_rng(seed)
    x = _initial(rng, size)
    values = evaluate(x)
    yield x, values
    while True:
        children = _offspring(x, *_fitness(values), rng)
        scores = evaluate(children)
        x = np.vstack([x, children])
        values = np.vstack([values, scores])
        keep = _survivors(x, values, size, rng)
        x, values = x[keep], values[keep]
        yield children, scores


def _progress(values, policies):
    beaten = _dominates(values * _DIRECTION, policies * _DIRECTION).any(axis=0)
    return values[:, 0].min(), beaten


def _changed(early, late, threshold):
    return (abs(early[0] - late[0]) > threshold
            or not np.array_equal(early[1], late[1]))


def _compare(x, values, policies, composition):
    cost, refs = values * _DIRECTION, policies * _DIRECTION
    front = _front_mask(cost)
    unique = np.zeros(len(x), dtype=bool)
    unique[np.unique(x, axis=0, return_index=True)[1]] = True
    beats = _dominates(cost, refs)
    beaten = _dominates(refs, cost).T
    internal = _dominates(refs, refs)
    ties = np.stack([
        (abs(cost - p) <= _EPS * np.maximum(1., np.maximum(abs(cost), abs(p)))).all(1)
        for p in refs
    ], axis=1)
    # Apply the emissions constraint only when reading individual policy goals.
    measures = np.column_stack((values, _preferences(x, composition)))
    eligible = np.flatnonzero(values[:, 0] <= 0)
    references = [int(np.argmin(values[:, 0]))]
    for column in range(1, measures.shape[1]):
        sign = 1 if column == 1 else -1
        references.append(int(eligible[np.argmin(sign * measures[eligible, column])])
                          if len(eligible) else None)
    return {
        "actions": x,
        "measures": measures,
        "front": front,
        "distinct_front": front & unique,
        "joint_search_front": front & unique & ~beaten.any(1),
        "joint_policy_front": ~(beats.any(0) | internal.any(0)),
        "beats_policy": beats,
        "beaten_by_policy": beaten,
        "ties_policy": ties,
        "policy_dominance": internal,
        "reference_indices": tuple(references),
        "difference_from_minimum_emissions": values - values[references[0]],
    }


def run(composition, coefficients, policy_actions, *, burn_fraction, seeds,
        population=100, generations=100, improvement=1.):
    """Compare supplied agent decisions with a common four-objective search.

    Supply one feed composition, a route-by-objective matrix, a matrix of
    terminal actions and the uncontrolled fraction's burning share. Net energy
    is positive for exports. Use distinct nonnegative integer seeds.

    Compare the half and full budgets. Extend every search once to twice the
    budget if any policy's dominance status changes or the best emissions
    value changes by more than 'improvement' (kg CO2e per tonne).

    Return individual and pooled archives in generation order, with all
    proposals retained. The six reference indices address emissions, cost,
    energy, resources, biological conversion and incineration, in that order.
    The final two are diagnostics. None denotes an empty feasible subset.
    """
    weights = np.asarray(coefficients, dtype=float)
    feed = np.asarray(composition, dtype=float)
    endpoints = np.atleast_2d(np.asarray(policy_actions, dtype=float))
    seeds = tuple(seeds)
    if weights.shape != (31, 4) or not np.isfinite(weights).all():
        raise ValueError("Expected four finite objectives for every route")
    if not seeds or len(set(seeds)) != len(seeds) or not len(endpoints):
        raise ValueError("Provide distinct seeds and at least one policy")
    if any(not isinstance(n, (int, np.integer)) or n < 0 for n in seeds):
        raise ValueError("Invalid random seed")
    if any(not isinstance(n, (int, np.integer)) or n < 2 or n % 2
           for n in (population, generations)):
        raise ValueError("Use positive even budgets")
    if not np.isfinite(improvement) or improvement < 0:
        raise ValueError("Invalid improvement threshold")

    def evaluate(x):
        return route_shares(x, feed, burn_fraction) @ weights

    policies = evaluate(endpoints)
    streams = [_search(seed, population, evaluate) for seed in seeds]
    histories = [[next(stream) for _ in range(generations)] for stream in streams]
    checks = []
    for history in histories:
        scores = np.vstack([y for _, y in history])
        early = _progress(scores[:len(scores) // 2], policies)
        late = _progress(scores, policies)
        checks.append(_changed(early, late, improvement))
    if any(checks):
        for stream, history in zip(streams, histories):
            history.extend(next(stream) for _ in range(generations))

    by_seed = {}
    for seed, history in zip(seeds, histories):
        actions, scores = (np.vstack(parts) for parts in zip(*history))
        by_seed[seed] = _compare(actions, scores, policies, feed)
    if len(seeds) == 1:
        pooled = by_seed[seeds[0]]
    else:
        pooled = _compare(np.vstack([v["actions"] for v in by_seed.values()]),
                          np.vstack([v["measures"][:, :4] for v in by_seed.values()]),
                          policies, feed)

    return {
        "generations": len(histories[0]),
        "by_seed": by_seed,
        "pooled": pooled,
        "policy_measures": np.column_stack((policies, _preferences(endpoints, feed))),
        "policy_differences": policies - pooled["measures"][pooled["reference_indices"][0], :4],
    }
