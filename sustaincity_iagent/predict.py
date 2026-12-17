"""Run a policy for each matching MSW country-year and return its final interventions."""

from importlib import import_module, resources
from pathlib import Path
from typing import Optional
import warnings

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from ._prediction_rules import COMPONENTS, IP_NAMES, action_rule, case_seed, select_rule
from .config import (
    DEFAULT_COUNTRY_DATA_FILE,
    DEFAULT_TRAIN_DATA_FILE,
    IAS_TO_REWARD_MODE,
    SUPPORTED_ARCHETYPES,
)


def _canonical_arch(value):
    name = str(value).strip().upper()
    return "Permissive" if name in ("PERMISSIVE", "PMM") else name


def _load_env_class(archetype: str, custom_env_module: Optional[str] = None):
    if custom_env_module is not None:
        return import_module(custom_env_module).MSWEnv
    if archetype not in SUPPORTED_ARCHETYPES:
        raise ValueError(f"Unknown archetype {archetype!r}. Choose from {sorted(SUPPORTED_ARCHETYPES)}.")
    return import_module(f".env.ENV_{archetype}", package=__package__).MSWEnv


def _get_default_train_data_path() -> Path:
    base = Path(resources.files("sustaincity_iagent"))
    return base / DEFAULT_TRAIN_DATA_FILE


def _get_default_country_data_path() -> Path:
    base = Path(resources.files("sustaincity_iagent"))
    return base / DEFAULT_COUNTRY_DATA_FILE


def _load_model(
    archetype: str,
    ias: str,
    reward_mode: str,
    model_path: Optional[str],
    use_builtin: bool,
) -> PPO:
    if use_builtin:
        if model_path is not None:
            raise ValueError("Set use_builtin_agent=False to use a custom model_path.")
        if archetype not in SUPPORTED_ARCHETYPES or ias not in IAS_TO_REWARD_MODE:
            raise ValueError(f"No built-in agent for {archetype!r}, {ias!r}.")
        if archetype == "Permissive" and ias in ("Scenario VII", "Scenario VIII"):
            raise FileNotFoundError(f"No built-in Permissive (PMM) agent for {ias}.")
        # packaged pre-trained agents live in IAgents/<arch>/<Scenario_*.zip>
        base = Path(resources.files("sustaincity_iagent"))
        agent_file = base / "IAgents" / archetype / f"{ias.replace(' ', '_')}.zip"
        if not agent_file.exists():
            raise FileNotFoundError(
                f"Built-in agent not found: {agent_file}. "
                "Check archetype/IAS or set use_builtin_agent=False and provide model_path."
            )
        model_path = agent_file
    else:
        if model_path is None:
            # default: assume user trained with train_msw_agent (same reward_mode)
            model_path = (
                Path.cwd()
                / f"training_results_{reward_mode}"
                / f"{reward_mode}_agent.zip"
            )
        else:
            model_path = Path(model_path)

    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    return PPO.load(str(model_path), device="cpu")


def _prepare_country_dataframe(country_data_path, sheet_name, archetype, ssp, replay_study):
    frame = pd.read_excel(country_data_path, sheet_name=sheet_name)
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    aliases = {"country": ("iso3c", "iso3"), "archetype": ("baseline_mode",)}
    for column, choices in aliases.items():
        if column not in frame:
            for name in choices:
                if name in frame:
                    frame[column] = frame[name]
                    break
    required = ["country", "archetype", "total_mass", *COMPONENTS]
    if replay_study:
        required.append("year")
    missing = [c for c in required if c not in frame]
    if missing:
        raise ValueError("Missing country data columns: " + ", ".join(missing))

    # Medians must cover this archetype and SSP across all supplied years.
    selected = frame["archetype"].map(_canonical_arch).eq(archetype)
    if "ssp" in frame:
        selected &= frame["ssp"].astype(str).str.strip().str.upper().eq(ssp.upper())
    frame = frame.loc[selected].copy()
    if frame.empty:
        raise ValueError(f"No matching rows for {archetype} in {ssp}.")

    key = next(c for c in ("iso3c", "iso3", "country") if c in frame)
    for column in {key, "country"}:
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing {column} in selected rows.")
    frame["_case_id"] = frame[key].astype(str).str.strip()
    if "year" in frame:
        years = pd.to_numeric(frame["year"], errors="coerce")
        if not np.isfinite(years).all() or (years % 1 != 0).any():
            raise ValueError("Each year must be a finite integer.")
        frame["year"] = years.astype(int)
    else:
        frame["year"] = None
    if frame.duplicated(["_case_id", "year"]).any():
        raise ValueError("Duplicate country/year in the selected data. Supply distinct years.")

    for col in ("total_mass", *COMPONENTS):
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
    mass = frame["total_mass"].to_numpy()
    shares = frame[list(COMPONENTS)].to_numpy()
    with np.errstate(over="ignore", under="ignore"):
        observed_mass = mass.astype(np.float32)
    if not np.isfinite(observed_mass).all() or (observed_mass <= 0).any():
        raise ValueError("total_mass must be positive, finite and representable in the observation.")
    if not np.isfinite(shares).all() or (shares < 0).any() or (shares > 1).any():
        raise ValueError("All nine waste fractions must be finite and in [0, 1].")
    # Allow rounding of nine shares to four decimal places, never percentages.
    if not np.allclose(shares.sum(axis=1), 1.0, rtol=0, atol=0.00045 + 1e-12):
        raise ValueError("The nine waste fractions must sum to one.")
    return frame


def _rollout(env, model, composition, total_mass, adjust):
    obs, _ = env.reset(options={"composition": composition.copy(), "total_mass": total_mass})
    total_reward = 0.0
    for step in range(env.max_steps):
        raw, _ = model.predict(obs, deterministic=True)
        if np.shape(raw) != (29,) or not np.isfinite(raw).all():
            raise ValueError("Expected 29 finite action increments from the policy.")
        action = adjust(obs, raw, step)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        if terminated or truncated:
            break
    else:
        raise RuntimeError("Environment did not terminate or truncate within max_steps.")

    final = np.asarray(obs[:len(IP_NAMES)], dtype=float)
    if final.shape != (29,) or not np.isfinite(final).all() or not np.isfinite(total_reward):
        raise ValueError("Invalid final interventions or cumulative reward.")
    result = dict(zip(IP_NAMES, final))
    result.update(
        steps=step + 1, terminated=bool(terminated), truncated=bool(truncated),
        total_reward=total_reward,
    )
    for key in (
        "total_carbon", "total_energy_input", "total_energy_output", "total_cost",
        "total_resource_output", "buffer", "biomass_score", "incineration_score",
        "incineration_norm", "fallback_on",
    ):
        result[key] = info.get(key)
    return result


def predict_msw_scenario(
    archetype: str,
    ias: str,
    ssp: str,
    *,
    reward_mode: Optional[str] = None,
    country_data_path: Optional[str] = None,
    sheet_name: Optional[str] = None,
    model_path: Optional[str] = None,
    use_builtin_agent: bool = True,
    save_to: Optional[str] = None,
    custom_env_module: Optional[str] = None,
    apply_comp_nudge: bool = True,
    replay_study: bool = False,
) -> pd.DataFrame:
    """Predict one complete MSW episode per matching country-year.

    Select the requested baseline archetype before computing composition medians.
    Pass the entire SSP sheet, including all years. The environment receives
    annual tonnes and the nine fractions through reset(options=...). Returned IP
    columns are the final state. Metric columns are environment diagnostics.

    Set apply_comp_nudge=False for direct policy actions without post-processing.
    replay_study=True requests the historical country-year hash and EU parameter
    sheet. Start Python with PYTHONHASHSEED=0 for this reconstruction. See the
    README for the scope of the reconstructed rules and the Permissive assumption.
    """
    archetype = _canonical_arch(archetype)
    if reward_mode is None:
        if ias not in IAS_TO_REWARD_MODE:
            raise ValueError(f"Unknown IAS {ias!r}. Choose from {list(IAS_TO_REWARD_MODE)}.")
        reward_mode = IAS_TO_REWARD_MODE[ias]
    if replay_study and (
        custom_env_module is not None or not apply_comp_nudge or not use_builtin_agent
        or reward_mode != IAS_TO_REWARD_MODE.get(ias)
    ):
        raise ValueError("Study replay requires built-in models, environments and prediction rules.")

    country_data_path = (
        _get_default_country_data_path() if country_data_path is None else Path(country_data_path)
    )
    if not country_data_path.is_file():
        raise FileNotFoundError(f"Country data not found: {country_data_path}")
    if save_to is None:
        save_to = f"country_predict_results_{reward_mode}_{archetype}_{ssp}.xlsx"
    output = Path(save_to)
    if output.resolve() == country_data_path.resolve():
        raise ValueError("Choose a different output path to preserve the country data.")
    source = ssp if sheet_name is None else sheet_name
    frame = _prepare_country_dataframe(country_data_path, source, archetype, ssp, replay_study)
    medians = frame[list(COMPONENTS)].median().to_dict()
    rule = select_rule(archetype, ias, ssp.upper(), apply_comp_nudge)
    env_cls = _load_env_class(archetype, custom_env_module)
    model = _load_model(archetype, ias, reward_mode, model_path, use_builtin_agent)
    conditional = archetype == "Permissive" and rule == "median" and use_builtin_agent
    if conditional:
        warnings.warn(
            "Permissive (PMM) uses its own weights with the common prediction rule. "
            "The historical PMM rule is unconfirmed.",
            UserWarning,
            stacklevel=2,
        )

    # Historical EU runs read per_CHN. The public EU environment defaults to per_EU.
    env_options = {"parameter_sheet": "per_CHN"} if replay_study and archetype == "EU" else {}
    env = env_cls(str(_get_default_train_data_path()), reward_mode=reward_mode, **env_options)
    results = []
    try:
        for _, row in frame.iterrows():
            year = int(row["year"]) if row["year"] is not None else None
            seed = None
            if rule in ("median", "ind_ssp4"):
                seed = case_seed(row["_case_id"], year, replay_study)
            composition = {key: float(row[key]) for key in COMPONENTS}
            mass = float(row["total_mass"])
            adjust = action_rule(rule, composition, medians, seed)
            episode = _rollout(env, model, composition, mass, adjust)
            results.append({
                "country": row["country"], "year": year,
                **{k: row[k] for k in ("iso3c", "iso3", "country_name", "income_id", "region_id") if k in row},
                "archetype": archetype, "ssp": ssp, "ias": ias, "reward_mode": reward_mode,
                "total_mass": mass, **composition,
                "prediction_rule": rule, "case_seed": seed, "replay_study": replay_study,
                "conditional": conditional, **episode,
            })
    finally:
        env.close()

    result_df = pd.DataFrame(results)
    result_df.to_excel(output, index=False)
    return result_df


__all__ = ["predict_msw_scenario"]
