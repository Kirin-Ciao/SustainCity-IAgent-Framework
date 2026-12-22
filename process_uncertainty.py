"""Paired Monte Carlo propagation of conversion yields and sorting efficiency."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Routes:
    """Distinct zero-based route positions. Plastic covers all sorted plastic routes."""

    digestion: int
    composting: int
    plastic: tuple[int, ...]
    incineration: int
    landfill: int

    def validate(self, count):
        ids = (self.digestion, self.composting, *self.plastic, self.incineration, self.landfill)
        if (not self.plastic or len(set(ids)) != len(ids)
                or any(not isinstance(i, (int, np.integer)) or not 0 <= i < count for i in ids)):
            raise ValueError("Supply distinct, valid route indices")


def _nonnegative(values, shape):
    x = np.broadcast_to(np.asarray(values, dtype=float), shape)
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected finite nonnegative values")
    return x


def _balance(a, b, tolerance):
    if not np.allclose(a, b, rtol=1e-12, atol=tolerance):
        raise ArithmeticError("Mass or emissions balance failed")


def _rank(values, top, tolerance):
    """Assign midranks and share available places within each numerical tie."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(order))
    seats = np.zeros((2, len(order)))
    start = 0
    while start < len(order):
        stop = start + 1
        # Anchor to the smallest value in the group to prevent chained ties.
        while stop < len(order) and values[order[stop]] - values[order[start]] <= tolerance:
            stop += 1
        group = order[start:stop]
        ranks[group] = (1 + start + stop) / 2.
        for row, limit in enumerate((1, top)):
            seats[row, group] = max(0, min(stop, limit) - start) / len(group)
        start = stop
    _balance(seats.sum(1), [1, top], 1e-12)
    return ranks, seats[0], seats[1]


def _summarize(baseline, totals, top, tolerance):
    original, first, leading = _rank(baseline, top, tolerance)
    ranked = [_rank(row, top, tolerance) for row in totals]
    ranks, wins, places = (np.stack(rows) for rows in zip(*ranked))
    gaps = totals - totals.min(axis=1, keepdims=True)

    # A tie across a cutoff can leave the original group undefined.
    retained = lost = replacements = None
    if (leading == 1).sum() == top:
        retained = (places[:, leading == 1] == 1).all(axis=1)
    if (first == 1).sum() == 1:
        lost = wins[:, first.argmax()] == 0
        replacements = wins[lost].sum(0)
        _balance(replacements.sum(), lost.sum(), 1e-12)

    quantiles = [.05, .5, .95]
    return {
        "baseline_rank": original,
        "ranks": ranks,
        "first_share": wins,
        "top_share": places,
        "first_frequency": wins.mean(axis=0),
        "top_frequency": places.mean(axis=0),
        "rank_quantiles": np.quantile(ranks, quantiles, axis=0),
        "gap_quantiles_gt": np.quantile(gaps, quantiles, axis=0),
        "mean_gap_gt": gaps.mean(axis=0),
        "original_group_retained": retained,
        "original_winner_lost": lost,
        "replacement_counts": replacements,
    }


def run(shares, tonnes, debits, energy_credit, material_credit, *, routes,
        gas_credit, compost_credit, sorting_burden, residual_incineration,
        bounds, seed, draws=500, top=3, tolerance_gt=1e-9):
    """Recompute emissions and ranks under shared process perturbations.

    'shares' has axes (pathway, country, route), 'tonnes' the first two axes.
    Debits include logistics and sorting. Debits and avoided emissions are
    positive kg CO2e per routed tonne, broadcastable to the shape of shares.
    Supply credits per cubic metre of biogas and per kg of finished compost,
    the sorting burden per tonne and the residual incineration fraction, each
    broadcastable to the shape of tonnes. Use Routes to identify the streams.

    Rows of bounds are lower and upper limits for biogas (m3/t wet feed),
    compost (kg/t wet feed) and plastic capture (fraction). All pathways and
    countries receive the same draw. No policy decisions are reoptimized.
    Ranks use aggregate net emissions in Gt CO2e. Frequencies are fractions.
    Quantiles are the fifth percentile, median and 95th percentile, in order.
    A tied baseline cutoff gives None for events requiring unique membership.
    """
    base = np.asarray(shares, dtype=float)
    if base.ndim != 3 or min(base.shape) < 1:
        raise ValueError("Supply a complete pathway-by-country-by-route panel")
    routes.validate(base.shape[-1])
    shape = base.shape[:-1]
    if np.shape(tonnes) != shape:
        raise ValueError("Align the annual masses with the flow panel")
    mass = _nonnegative(tonnes, shape)
    if np.any(mass <= 0) or np.any(base < 0) or not np.isfinite(base).all():
        raise ValueError("Invalid annual mass or routing fraction")
    _balance(base.sum(axis=-1), 1., 1e-6)
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Use a positive number of draws")
    if not isinstance(top, (int, np.integer)) or not 1 <= top <= len(base):
        raise ValueError("Invalid rank cutoff")
    if not np.isfinite(tolerance_gt) or tolerance_gt < 0:
        raise ValueError("Invalid ranking tolerance")
    limits = _nonnegative(bounds, (3, 2))
    if np.shape(bounds) != (3, 2) or np.any(limits[:, 1] < limits[:, 0]):
        raise ValueError("Provide ordered lower and upper bounds for three parameters")
    if limits[1, 1] > 1000 or limits[2, 1] > 1:
        raise ValueError("Check compost yield and capture units")

    debit = _nonnegative(debits, base.shape)
    energy = _nonnegative(energy_credit, base.shape)
    material = _nonnegative(material_credit, base.shape)
    gas_factor = _nonnegative(gas_credit, shape)
    compost_factor = _nonnegative(compost_credit, shape)
    sorting = _nonnegative(sorting_burden, shape)
    burn = _nonnegative(residual_incineration, shape)
    if np.any(burn > 1):
        raise ValueError("Residual incineration must be a fraction")
    digester, yard = routes.digestion, routes.composting
    plastic = list(routes.plastic)
    incinerator, landfill = routes.incineration, routes.landfill
    sorted_plastic = base[..., plastic].sum(-1)
    net = debit - energy - material
    initial = (base * net).sum(-1)
    residual = burn * net[..., incinerator] + (1 - burn) * net[..., landfill] + sorting
    transfer = sorted_plastic * residual - (base[..., plastic] * net[..., plastic]).sum(-1)

    def evaluate(gas=None, compost=None, capture=1.):
        # Missed material keeps the sorting burden already incurred upstream.
        flow = base.copy()
        missed = sorted_plastic * (1. - capture)
        flow[..., plastic] *= capture
        flow[..., incinerator] += missed * burn
        flow[..., landfill] += missed * (1. - burn)
        _balance(flow.sum(-1), base.sum(-1), 1e-12)
        _balance(flow[..., plastic].sum(-1) + missed, sorted_plastic, 1e-12)

        # Replace only the relevant credits, keeping the other products fixed.
        gas_avoidance = energy[..., digester] if gas is None else gas * gas_factor
        compost_avoidance = material[..., yard] if compost is None else compost * compost_factor
        updated_energy = energy.copy()
        updated_material = material.copy()
        updated_energy[..., digester] = gas_avoidance
        updated_material[..., yard] = compost_avoidance
        per_tonne = (flow * (debit - updated_energy - updated_material)).sum(-1) + missed * sorting

        # Check the independent change-only accounting identity.
        check = initial + (1 - capture) * transfer
        check += base[..., digester] * (energy[..., digester] - gas_avoidance)
        check += base[..., yard] * (material[..., yard] - compost_avoidance)
        _balance(per_tonne, check, 2e-9)
        total = (per_tonne * mass).sum(axis=1) / 1e12
        if not np.isfinite(total).all():
            raise ArithmeticError("Nonfinite emissions")
        return total

    baseline = evaluate()
    _balance(baseline, (initial * mass).sum(axis=1) / 1e12, 1e-12)
    boundaries = np.empty((3, 2, len(base)))
    for parameter in range(3):
        for edge in range(2):
            setting = [None, None, 1.]
            setting[parameter] = limits[parameter, edge]
            boundaries[parameter, edge] = evaluate(*setting)

    rng = np.random.Generator(np.random.PCG64(seed))
    uniform = rng.random((draws, 3))
    samples = limits[:, 0] + (limits[:, 1] - limits[:, 0]) * uniform
    totals = np.stack([evaluate(*draw) for draw in samples])
    return {
        "baseline_gt": baseline,
        "one_at_a_time_gt": boundaries,
        "draws": samples,
        "totals_gt": totals,
        **_summarize(baseline, totals, top, tolerance_gt),
    }
