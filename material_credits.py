"""Sensitivity of climate benefits and pathway rankings to material credits.

All trajectories act on the same physical system. The change in annual
emissions is the fraction of avoided emissions removed in that year.
"""

import numpy as np


def _array(values):
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("All inputs must be finite")
    return array


def grid_mix(shares, intensities):
    """Weight technology intensities by generation shares along the last axis."""
    weights, factors = _array(shares), _array(intensities)
    if (weights.ndim == 0 or np.any(weights < 0) or np.any(factors < 0)
            or not np.allclose(weights.sum(-1), 1., rtol=0., atol=1e-10)):
        raise ValueError("Invalid generation shares or intensity")
    return (weights * np.broadcast_to(factors, weights.shape)).sum(-1)


def annual_credits(tonnes, route_shares, avoidance):
    """Apply material-specific avoided kg per routed tonne exactly once.

    The last axis of route_shares indexes routes. The final two axes of
    avoidance index routes and materials. Include each recovery process once.
    """
    mass, flows, factors = map(_array, (tonnes, route_shares, avoidance))
    if (flows.ndim < 1 or factors.ndim < 2 or flows.shape[:-1] != mass.shape
            or factors.shape[-2:] != (flows.shape[-1], 7)):
        raise ValueError("Incompatible route and material axes")
    if (np.any(mass <= 0) or np.any(flows < 0) or np.any(factors < 0)
            or not np.allclose(flows.sum(-1), 1., rtol=0., atol=1e-6)):
        raise ValueError("Check mass, route balance and credit signs")
    rate = np.broadcast_to(factors, flows.shape + (7,))
    return ((mass[..., None] * flows)[..., None] * rate).sum(axis=-2)


def _trajectories(intensity, years):
    grid = _array(intensity)
    if (grid.ndim != 2 or grid.shape[1] != years + 1 or not len(grid)
            or np.any(grid < 0) or np.any(grid[:, 0] <= 0)):
        raise ValueError("Supply complete trajectories with a positive base intensity")
    # Keep reversals and compare complete trajectories by their final reduction.
    cuts = 1. - grid[:, 1:] / grid[:, :1]
    primary = 1 + int(cuts[:, -1].argmax())
    return np.vstack((np.zeros(years), cuts, np.ones(years))), primary


def _slopes(points):
    """Separate intercept regressions of benefit on each standardized axis."""
    observations = points.reshape(-1, 3)
    predictors = observations[:, :2]
    response = -observations[:, 2]
    if len(response) < 2 or not np.isfinite(observations).all():
        raise ValueError("Need at least two complete observations in each comparison")
    scale = predictors.std(axis=0, ddof=0)
    if np.any(scale == 0):
        raise ValueError("A constant predictor has no standardized slope")
    z = (predictors - predictors.mean(0)) / scale
    return (z.T @ (response - response.mean())) / (z * z).sum(0)


def _intervals(first, last):
    """Positive leading intervals when all years share one reduction in [0, 1]."""
    r0, e0 = first
    r1, e1 = last
    start = np.array([r0, e0, r0 - e0])
    change = np.array([r1, e1, r1 - e1]) - start
    roots = np.full(3, np.nan)
    np.divide(-start, change, out=roots, where=change != 0)
    roots[(roots < 0) | (roots > 1)] = np.nan
    knots = sorted({0., 1., *(v for v in roots if np.isfinite(v))})

    def leads(fraction, axis):
        r, e, difference = start + fraction * change
        if axis == 0:
            return r > 0 and difference > 0
        return e > 0 and difference < 0

    def interval(axis):
        spans = [(a, b) for a, b in zip(knots, knots[1:]) if leads((a + b) / 2., axis)]
        if not spans:
            return None
        lo, hi = spans[0][0], spans[-1][1]
        return (lo, hi, bool(lo == 0 and leads(0., axis)), bool(hi == 1 and leads(1., axis)))

    return {"resource": interval(0), "energy": interval(1), "roots": roots}


def _summarize(betas, counts):
    slopes = np.asarray(betas)
    resource, energy = slopes[..., 0], slopes[..., 1]
    difference = resource - energy
    return {
        "observations": np.array(counts),
        "resource_slope": resource,
        "energy_slope": energy,
        "difference": difference,
        "change": difference - difference[0],
        "resource_leads": (resource > 0) & (difference > 0),
        "energy_leads": (energy > 0) & (difference < 0),
        "common_reduction": [_intervals(a, b) for a, b in zip(slopes[0], slopes[-1])],
    }


def _inventory(resource, energy, emissions, credits):
    r, e, g, avoided = map(_array, (resource, energy, emissions, credits))
    if e.shape != r.shape or g.shape != r.shape or avoided.shape != r.shape + (7,):
        raise ValueError("Supply aligned observations and seven material credits per row")
    if np.any(avoided < 0):
        raise ValueError("Use physically verified, nonnegative avoided emissions")
    return np.stack([r, e, g], axis=-1), avoided.sum(axis=-1)


def _period_slopes(points):
    """Refit on all observations for the combined period."""
    return np.stack([*(_slopes(block) for block in points), _slopes(points)])


def _sample(sample, years):
    indices, *values = sample
    index = np.asarray(indices)
    records, credit = _inventory(*values)
    if (index.ndim != 1 or index.dtype.kind not in "iu" or index.shape != credit.shape
            or not np.array_equal(np.unique(index), np.arange(years))):
        raise ValueError("Use a vector of zero-based year positions covering every year")
    return index, records, credit


def run(resource, energy, emissions, tonnes, credits, grid_intensity, *, sample=None):
    """Apply each complete reference grid to every pathway, including the baseline.

    Inputs have axes (year, country, pathway), with the reference pathway first.
    Annual units are kg of resource, MJ of net energy output, kg CO2e and wet
    tonnes. Credits are positive kg CO2e with an extra axis for seven materials.
    Each row of grid_intensity contains a base intensity followed by yearly values.
    Optional sample rows exclude the reference pathway and are passed as
    (year index, resource, energy, emissions, credits), in the same units.

    Cases start with zero removal, then the supplied trajectories in order,
    and end with full removal. Rank columns exclude the reference. The final period
    pools observations for national slopes and averages annual totals for global
    comparisons. Slopes use Mt CO2e for national and sample rows, kg CO2e/t for
    within-country changes and Gt CO2e for aggregate differences.
    Common-reduction intervals give lower and upper bounds and two inclusion
    flags. Roots correspond to the resource slope, energy slope and difference.
    """
    records, credit = _inventory(resource, energy, emissions, credits)
    mass = _array(tonnes)
    if (mass.ndim != 3 or mass.shape != credit.shape or np.any(mass <= 0)
            or min(mass.shape) < 1 or mass.shape[2] < 3):
        raise ValueError("Expected a complete panel and at least two alternatives")
    years, countries, paths = mass.shape
    reductions, primary = _trajectories(grid_intensity, years)
    slopes = {"national": [], "within_tonne": [], "global": []}
    n = countries * (paths - 1)
    counts = {
        "national": [n] * years + [n * years],
        "within_tonne": [n] * years + [n * years],
        "global": [paths - 1] * (years + 1),
    }
    if sample is not None:
        index, sample_values, sample_credit = _sample(sample, years)
        slopes["sample"] = []
        counts["sample"] = np.bincount(index.astype(int)).tolist() + [len(index)]

    global_totals = []
    for cut in reductions:
        adjusted = records.copy()
        adjusted[..., 2] += cut[:, None, None] * credit
        alternatives = adjusted[:, :, 1:]
        slopes["national"].append(_period_slopes(alternatives / 1e9))
        unit = alternatives / mass[:, :, 1:, None]
        centered = unit - unit.mean(axis=2, keepdims=True)
        slopes["within_tonne"].append(_period_slopes(centered))

        # Aggregate in physical units before comparing each path with the baseline.
        totals = adjusted.sum(axis=1)
        totals = np.concatenate([totals, totals.mean(axis=0, keepdims=True)])
        delta = (totals[:, 1:] - totals[:, :1]) / [1e9, 1e12, 1e12]
        slopes["global"].append(np.stack([_slopes(v) for v in delta]))
        global_totals.append(totals[..., 2])
        if sample is not None:
            selected = sample_values.copy()
            selected[:, 2] += cut[index] * sample_credit
            selected /= 1e9
            separate = [_slopes(selected[index == j]) for j in range(years)]
            slopes["sample"].append(np.stack([*separate, _slopes(selected)]))

    totals = np.stack(global_totals)
    values = totals[:, :, 1:]
    # Competition ranks use unrounded emissions. The baseline is never ranked.
    ranks = 1 + (values[..., :, None] < values[..., None, :]).sum(axis=-2)
    return {
        "reductions": reductions,
        "primary_index": primary,
        "slopes": {k: _summarize(v, counts[k]) for k, v in slopes.items()},
        "global_emissions": totals,
        "relative_emissions": values - totals[:, :, :1],
        "ranks": ranks,
        "order_unchanged": (ranks == ranks[0]).all(-1),
        "first_unchanged": ((ranks == 1) == (ranks[0] == 1)).all(-1),
    }
