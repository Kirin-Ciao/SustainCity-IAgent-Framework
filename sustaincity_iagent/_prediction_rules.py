"""Post-policy rules for the 29 MSW interventions. No training or file I/O."""

import hashlib
import sys

import numpy as np


COMPONENTS = ("food", "glass", "metal", "paper", "plastic", "rubber", "wood", "yard", "other")
# IP4 through IP11 are conditional distributions. IP1, IP2 and IP3 stand alone.
GROUPS = ((3, 10), (10, 12), (12, 14), (14, 17), (17, 20), (20, 23), (23, 26), (26, 29))
IP_NAMES = ("IP1", "IP2", "IP3") + tuple(
    f"IP{group}_{i + 1}" for group, (start, end) in enumerate(GROUPS, 4)
    for i in range(end - start)
)
# Only the first four food coordinates receive a composition adjustment.
_MEDIAN_WEIGHTS = (
    (-0.6, -0.2, 1.0, 0.8), (0.8, -0.8), (0.8, -0.8),
    (1.0, -0.6, -0.4), (1.0, -0.5, -0.5), (0.6, -0.3, -0.3),
    (0.6, -0.3, -0.3), (0.9, -0.45, -0.45),
)
_SSP3_WEIGHTS = _MEDIAN_WEIGHTS[:3] + (
    (0.6, -0.4, -0.2), (0.6, -0.4, -0.2), (0.5, -0.3, -0.2),
    (0.4, -0.2, -0.2), (0.7, -0.3, -0.4),
)


def case_seed(country, year, replay_study):
    """Keep a country's random stream independent of input order and row count."""
    if replay_study:
        if sys.flags.hash_randomization:
            raise ValueError("Start Python with PYTHONHASHSEED=0 for study replay.")
        return hash((country, year)) & 0xFFFFFFFF
    key = f"{country}\0{year}".encode("utf-8")
    return int.from_bytes(hashlib.blake2s(key, digest_size=4).digest(), "little")


def select_rule(arch, ias, ssp, apply_comp_nudge):
    if not apply_comp_nudge or arch == "US":
        return "direct"
    if arch == "IND":
        if (ias, ssp) == ("Scenario VII", "SSP3"):
            return "ind_ssp3"
        if (ias, ssp) == ("Scenario VIII", "SSP4"):
            return "ind_ssp4"
    return "median"


def _nudge(action, composition, medians, *, ssp3=False):
    weights = _SSP3_WEIGHTS if ssp3 else _MEDIAN_WEIGHTS
    scale = 0.03 if ssp3 else 0.12
    adjusted = np.asarray(action, dtype=np.float32).copy()
    for key, (start, _), group in zip(COMPONENTS, GROUPS, weights):
        deviation = float(composition[key]) - (1.0 / 9.0 if ssp3 else float(medians[key]))
        for offset, weight in enumerate(group):
            adjusted[start + offset] += weight * scale * deviation
    return np.clip(adjusted, -0.2, 0.2)


def action_rule(rule, composition, medians, seed):
    """Prepare one case. Reuse the same perturbation or targets at every step."""
    if rule == "direct":
        return lambda obs, raw, step: raw

    if rule == "ind_ssp3":
        def constrained(obs, raw, step):
            if step == 0:
                raw = _nudge(raw, composition, medians, ssp3=True)
            return _ssp3_projection(obs[:29], np.clip(raw, -0.2, 0.2), composition)

        return constrained

    rng = np.random.default_rng(seed)
    if rule == "ind_ssp4":
        targets = rng.uniform(0.3, 0.6, size=2)

        def toward_targets(obs, raw, step):
            adjusted = _nudge(raw, composition, medians)
            adjusted[:2] = np.clip(targets - obs[:2], -0.2, 0.2)
            return adjusted

        return toward_targets

    if rule != "median":
        raise ValueError(f"Unknown prediction rule {rule!r}")
    noise = rng.normal(0.0, 0.01, size=29)

    def with_noise(obs, raw, step):
        return np.clip(_nudge(raw, composition, medians) + noise, -0.2, 0.2)

    return with_noise


# IND, Scenario VII with SSP3. These constraints belong to the prediction
# procedure. They do not change the policy weights or any environment reward.
_RECOVERY = GROUPS[1:7]  # glass, metal, paper, plastic, rubber and wood
_CAP = 0.60
_TARGET = 0.02


def _normalise(state):
    for start, end in GROUPS:
        group = state[start:end]
        if group.sum() <= 1e-8:
            group[:] = 0.0
            group[0] = 1.0
        else:
            np.clip(group, 0.0, 1.0, out=group)
            group /= max(1e-9, float(group.sum()))


def _biological_use(state):
    return float(state[0]) * (float(state[1]) * float(state[5:9].sum()) + float(state[26]))


def _limit_use(state, limit, floor):
    """Scale the recycling mean and the biological-use proxy before redistribution."""
    _normalise(state)
    state[:2] = np.clip(state[:2], floor, _CAP)
    bound = limit + 1e-6
    average = float(np.mean([state[start] for start, _ in _RECOVERY]))
    if average > bound:
        factor = bound / (average + 1e-9)
        for start, end in _RECOVERY:
            group = state[start:end]
            group[0] *= factor
            if group.sum() <= 1e-8:
                group[:] = 0.0
                group[0] = 1.0
            else:
                group /= group.sum()
    raw = _biological_use(state)
    if min(raw, 5.0) / 5.0 > bound:
        factor = bound * 5.0 / (raw + 1e-9)
        state[5:9] *= factor
        state[26] *= factor
        for group in (state[3:10], state[26:29]):
            group /= max(1e-9, float(group.sum()))
    _normalise(state)
    np.clip(state, 0.0, 1.0, out=state)


def _split_first(group, share):
    """Keep relative shares of the remaining routes, with landfill as fallback."""
    group[0] = share
    remaining = group[1:]
    total = float(remaining.sum())
    if total <= 1e-8:
        remaining[:] = 0.0
        remaining[-1] = 1.0 - share
    else:
        remaining[:] = remaining / total * (1.0 - share)


def _redistribute(state, composition):
    _normalise(state)
    recovered = sum(float(state[start]) for start, _ in _RECOVERY)
    budget = min(6 * _TARGET, max(recovered, 6 * 0.0015))
    weights = [max(composition[key], 1e-9) for key in COMPONENTS[1:7]]
    weight_sum = sum(weights)
    for (start, end), weight in zip(_RECOVERY, weights):
        _split_first(state[start:end], budget * (weight / weight_sum))

    # Split the biological-use target between yard composting and food routes.
    target = min(max(min(_biological_use(state), 5.0) / 5.0, 0.003), _TARGET)
    if state[0] > 1e-9:
        volume = target * 5.0 / float(state[0])
        denom = composition["food"] + composition["yard"] + 1e-9
        food = composition["food"] / denom
        yard = composition["yard"] / denom
        _split_first(state[26:29], min(volume * yard, 0.5))
        share = min(volume * food / max(float(state[1]), 1e-9), _CAP)
        digestion, other = 0.8 * food + 0.2, 0.2 * food + 0.1
        total = digestion + other + 1e-9
        state[5] = share * (digestion / total)
        state[7] = share * (other / total)
        rest = 1.0 - (state[5] + state[7])
        indices = [3, 4, 6, 8, 9]
        previous = state[indices]
        if previous.sum() <= 1e-8:
            state[indices] = 0.0
            state[3] = rest
        else:
            state[indices] = previous / previous.sum() * rest
    _limit_use(state, _CAP, 0.0)


def _ssp3_projection(current, action, composition):
    """Project twice onto increments that the environment can actually apply."""
    current = np.asarray(current, dtype=float)
    action = np.asarray(action, dtype=float)
    for _ in range(2):
        state = np.clip(current + action, 0.0, 1.0)
        _normalise(state)
        _limit_use(state, _TARGET, 0.595)
        _limit_use(state, _CAP, 0.0)
        _redistribute(state, composition)
        action = np.clip(state - current, -0.2, 0.2)
    return action
