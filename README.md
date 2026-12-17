# SustainCity-IAgent-Framework
Sustainable City Intelligent-Agent Decision Framework, initially developed for municipal solid waste management and designed to be extensible to broader urban sustainability applications.

---

## 1. Overview

`SustainCity-IAgent-Framework` is a Python package that provides:

- **Reinforcement-learning (RL) environments** for six municipal solid waste (MSW) management archetypes  
  (`JPN`, `EU`, `US`, `CHN`, `IND`, `Permissive`);
- A **training interface** to learn intelligent agents (IAgents) under different intelligent-agent scenarios (IAS);
- A **prediction interface** to directly apply **pre-trained IAgents** or user-trained agents to country-level data.

The package was developed for the experiments in our MSW intelligent management study.  
Although the initial case is MSW, the design and APIs are intended to be extensible to other urban sustainability applications.

---

## 2. Installation

### 2.1 From PyPI

For the corrected prediction interface in Section 5.2, install the `MSW` branch
from source as shown in Section 2.2. The original 1.0.0 release predates the
country-input and multi-step prediction fixes.

To install the packaged release from PyPI, run

```bash
pip install sustaincity-iagent
```

This command installs:

- `sustaincity_iagent` (this package);
- `gymnasium`, `stable-baselines3`, `pandas`, `numpy`, `matplotlib` and other required libraries.

> **Note:** The package has been tested with Python 3.11.  
> We recommend using a fresh virtual environment (e.g. `conda` or `venv`) before installation.

### 2.2 From source (for developers)

To work with the latest development version or modify the framework locally, clone the repository and install it in **editable** mode:

```bash
git clone --branch MSW https://github.com/Kirin-Ciao/SustainCity-IAgent-Framework.git
cd SustainCity-IAgent-Framework
python -m pip install -e .
```

The `-e` flag (editable mode) allows you to modify the source code in this folder and immediately test the changes without reinstalling the package.

## 3. Package structure

After installation, the package layout is (simplified):

```text
sustaincity_iagent/
  __init__.py
  config.py                 # IAS–reward mapping, archetype & SSP lists
  train.py                  # training API
  predict.py                # prediction API
  env/
    ENV_JPN.py
    ENV_EU.py
    ENV_US.py
    ENV_CHN.py
    ENV_IND.py
    ENV_Permissive.py
  IAgents/
    JPN/
      Scenario_I.zip
      ...
      Scenario_IX.zip
    EU/
      ...
    US/
    CHN/
    IND/
    Permissive/
  data/
    train_data.xlsx # example training data
    country_data.xlsx       # country-level predicted MSW amounts and fractions across SSPs
```

At the top level of the repository, you will also find:

- `pyproject.toml` – packaging configuration;  
- `LICENSE` – Apache 2.0 license;  
- `README.md` – this documentation file.

## 4. Intelligent-Agent Scenarios (IAS) and reward modes

Internally, each Intelligent-Agent Scenario (IAS) is implemented as a **reward mode** in the RL environments.  
The mapping is defined in `sustaincity_iagent.config.IAS_TO_REWARD_MODE`:

| IAS label     | Reward mode string           |
|--------------|------------------------------|
| Scenario I   | `carbon`                     |
| Scenario II  | `carbon_cost`                |
| Scenario III | `carbon_energy`              |
| Scenario IV  | `carbon_resource`            |
| Scenario V   | `carbon_biomass_led`         |
| Scenario VI  | `carbon_incineration_led`    |
| Scenario VII | `ssp3_weighted_carbon`       |
| Scenario VIII| `ssp4_weighted_multi`        |
| Scenario IX  | `ssp5_cost_service_led`      |

Users only need to choose the IAS label (e.g. `"Scenario VIII"`); the framework automatically translates it into the corresponding internal `reward_mode` string.

The list of supported archetypes and SSPs is also defined in `config.py`:

- `SUPPORTED_ARCHETYPES = ["JPN", "EU", "US", "CHN", "IND", "Permissive"]`
- `SUPPORTED_SSP = ["SSP1", "SSP2", "SSP3", "SSP4", "SSP5"]`

These constants are exposed to the user and can be imported as:

```python
from sustaincity_iagent.config import IAS_TO_REWARD_MODE, SUPPORTED_ARCHETYPES, SUPPORTED_SSP
```

## 5. Quick start

### 5.1 Training your own intelligent agent

This example trains a PPO agent for the **CHN archetype** under **Scenario VIII**  
(IAS = Scenario VIII → reward mode `ssp4_weighted_multi`), using the example training data
packaged in `data/train_data_example.xlsx`.

We recommend running the example from a normal working directory (not inside the repository),
after you have installed the package via:

- `pip install sustaincity-iagent`, or
- `python -m pip install -e .` (from the cloned repository).

```python
from sustaincity_iagent import train_msw_agent
from sustaincity_iagent.config import IAS_TO_REWARD_MODE

# Optional: inspect the IAS → reward_mode mapping
print(IAS_TO_REWARD_MODE["Scenario VIII"])  # 'ssp4_weighted_multi'

model_path = train_msw_agent(
    archetype="CHN",          # one of: JPN, EU, US, CHN, IND, Permissive
    ias="Scenario VIII",      # IAS label, see Section 4
    # reward_mode=None,       # usually let the function infer this from IAS
    # train_data_path=None,   # use packaged example train_data_example.xlsx
    total_timesteps=200_000,  # training steps (adjust as needed)
    ent_coef=0.005,           # PPO entropy coefficient
    # output_dir=None,        # default: ./training_results_<reward_mode>
    # custom_env_module=None, # advanced: custom ENV module (optional)
    print_details=True        # print detailed information after training (default True)
)

print("Trained model saved at:", model_path)
```

**What this call does:**

1. **Selects the environment** based on `archetype`  
   e.g. `archetype="CHN"` → `sustaincity_iagent.env.ENV_CHN.MSWEnv`.
2. **Maps the IAS to an internal reward mode** using `IAS_TO_REWARD_MODE`.
3. **Loads training data**:
   - If `train_data_path` is `None`, the built-in example `data/train_data_example.xlsx`
     is used (for demonstration and testing);
   - You can provide your own training data file (see Section 5.1.1).
4. **Trains a PPO agent** with Stable-Baselines3 for the specified number of timesteps,
   and logs training metrics via a callback.
5. **Saves the trained model** as a `.zip` file and returns its path.
6. If `print_details=True` (default), the function:
   - prints a textual overview of the intervention scheme structure; and
   - runs one deterministic evaluation episode with the trained policy; and
   - prints the final intervention decision, episode info, and cumulative reward.

---

#### 5.1.1 Training data – using your own file

You can replace the packaged example training data with your own file, as long as the
structure (columns, units, semantics) is consistent with `data/train_data_example.xlsx`:

```python
model_path = train_msw_agent(
    archetype="CHN",
    ias="Scenario II",
    train_data_path=r"C:\path\to\my_train_data.xlsx",  # custom training data
    total_timesteps=300_000,
)
```

**Important:**

- Each row in your custom `train_data.xlsx` should represent one sample
  (e.g., a country, a city, or a scenario);
- Column names and units should follow the same convention as
  `train_data_example.xlsx`, as described in the paper and supplementary materials.

---

#### 5.1.2 Controlling detailed logging

The training interface provides a simple switch to control how much detail is printed
after training:

- `print_details=True` (default)  
  - prints:
    - a structural description of the intervention scheme; and
    - one evaluation episode’s final intervention decision, info, and cumulative reward.
- `print_details=False`  
  - leaves only the regular Stable-Baselines3 training logs
    (e.g., `rollout/ep_rew_mean`) on the console.

Example:

```python
# Quiet training: no post-training intervention summary is printed
model_path = train_msw_agent(
    archetype="CHN",
    ias="Scenario VIII",
    total_timesteps=200_000,
    print_details=False,
)
```

---

### 5.2 Predicting interventions with the packaged agents

The repository contains 52 trained PPO agents. Five archetypes have all nine
scenarios. Permissive (PMM) has Scenarios I–VI and IX. Requesting VII or VIII for
PMM raises an error. The package never substitutes another archetype's weights.

```python
from sustaincity_iagent import predict_msw_scenario

df = predict_msw_scenario(
    archetype="CHN",
    ias="Scenario VIII",
    ssp="SSP4",
    save_to="CHN_VIII_SSP4.xlsx",
)
print(df[["country", "year", "steps", "IP1", "IP2", "IP11_3"]].head())
```

One call returns **only rows assigned to the requested baseline archetype**.
For example, the packaged SSP4 sheet gives 138 CHN country-years. To compare all
six archetypes, run the applicable agents separately. In the study, Scenarios I–VI
use SSP1, VII uses SSP3, VIII uses SSP4 and IX uses SSP5.

**What changed.** The previous prediction wrapper called an empty reset, which
sampled training inputs, and stopped after a single action. The corrected wrapper
passes the row's nine waste fractions and annual mass in tonnes to
`env.reset(options=...)`. It then calls the deterministic policy on each new
observation until termination or truncation. Packaged environments allow at most
20 steps. Scenarios V and VI can stop early. No model weights were changed.

The returned DataFrame and Excel file include the inputs, all 29 final intervention
coordinates (`IP1` through `IP11_3`), step count, stop flags, cumulative reward,
prediction rule and available final environment metrics. The last three columns of
the IP vector describe yard waste. Each conditional group from IP4 through IP11
sums to one separately. The metrics in `info` are environment diagnostics. A
separate evaluation is needed for life-cycle or electricity accounting.

`save_to` sets the output filename. If omitted, the function writes
`country_predict_results_<reward_mode>_<archetype>_<ssp>.xlsx` in the current
directory. Use a different path for each run you want to retain.

#### 5.2.1 Prediction rules and reproducibility

| Case | Action sent to the environment |
| --- | --- |
| US | Direct deterministic policy action, with the action limits stored in the agent. |
| IND, Scenario VII, SSP3 | First-step composition adjustment, followed by the scenario's two-pass constraint projection at each step. The target interval for IP1 and IP2 is 0.595–0.6. |
| IND, Scenario VIII, SSP4 | Composition adjustment and two country-year targets for IP1 and IP2 drawn once from 0.3–0.6. Each increment is limited to ±0.2. |
| Other applicable cases | Adjust IP4–IP11 for deviations from the group medians at scale 0.12, add the same country-year Gaussian vector at each step (standard deviation 0.01) and clip increments to ±0.2. |

The common rule for PMM is an assumption because its dedicated historical
prediction entry point could not be confirmed. The function warns and marks
these results `conditional=True`. To see direct policy actions without any
inference adjustments, set `apply_comp_nudge=False`.

For ordinary predictions the country-year seed comes from a stable BLAKE2s
digest. The EU environment uses its packaged `per_EU` parameters. For a
reconstruction of the study scripts, start Python with `PYTHONHASHSEED=0` and
pass `replay_study=True`. For example, save this as `replay.py`.

```python
from sustaincity_iagent import predict_msw_scenario

df = predict_msw_scenario(
    "EU", "Scenario VI", "SSP1",
    replay_study=True,
    save_to="EU_VI_SSP1_replay.xlsx",
)
```

Run `PYTHONHASHSEED=0 python replay.py` in a POSIX shell, or use PowerShell.

```powershell
$env:PYTHONHASHSEED = "0"
python replay.py
```

Replay uses the study's `hash((country_id, year)) & 0xffffffff` recipe and
the EU prediction script's historical `per_CHN` parameter sheet. This sheet
can change rewards and stopping times. Training defaults are unchanged.
Replay requires the packaged models and environments. The original process
hash salt is unknown. The surviving US script uses direct actions and does
not reproduce all archived US endpoints. Neither mode guarantees an exact
match to historical tables. National annual quantities are far above the
0.5–2 tonne training reset range, so policy actions may saturate even when
the observations differ.

Run the prediction regression tests from the repository root with
`python -m unittest discover -s tests -v`.

#### 5.2.2 Using a trained model of your own

Pass the ZIP returned by `train_msw_agent` and select `use_builtin_agent=False`.

```python
from sustaincity_iagent import predict_msw_scenario

df = predict_msw_scenario(
    "CHN", "Scenario VIII", "SSP4",
    use_builtin_agent=False,
    model_path="training_results_ssp4_weighted_multi/ssp4_weighted_multi_agent.zip",
    save_to="custom_CHN_VIII.xlsx",
)
```

## 6. Country-level data for prediction

The package includes a default country-level dataset  
`data/country_data.xlsx`, which is used by `predict_msw_scenario`
when `country_data_path` is not specified.

### 6.1 Origin of the default dataset

The default country-level data are derived from a  
**random-forest + SSPs**–based global MSW generation projection
framework developed in:

> Cao, Q. et al.  
> *Expediting co-benefits of tailored municipal solid waste management strategies globally.*  
> Nat. Sustain. 8, 1164–1176 (2025).

In that work, country-level MSW quantities and related drivers are
projected under multiple Shared Socioeconomic Pathways (SSPs) using
a machine-learning model (random forest) calibrated on multi-source
socioeconomic, demographic and waste-generation statistics.

`country_data.xlsx` provides, for each SSP (separate Excel sheet):

- projected MSW generation and related variables at the country level;  
- a consistent **archetype assignment** for each country;  
- additional explanatory variables used in the analyses.

The package uses this dataset as a **ready-to-use example** to  
reproduce and extend the MSW intelligent-management scenarios.

### 6.2 File structure

The packaged workbook contains SSP1–SSP5 sheets. The prediction call reads
the sheet named by `ssp` unless `sheet_name` overrides it. If the sheet
includes an `ssp` column, only matching rows are used.

| Input | Meaning |
| --- | --- |
| `country`, `iso3c` or `iso3` | Country identifier. If both names and codes are present, the code identifies the random stream and the country-year key. |
| `archetype` or `baseline_mode` | Baseline policy assignment. PMM and Permissive are aliases. |
| `year` | Integer year. Required for study replay and for multiple years per country. Single-year custom datasets may omit it in ordinary mode. |
| `total_mass` | Positive annual quantity in tonnes, equal to the sum of the nine component masses. |
| `food`, `glass`, `metal`, `paper`, `plastic`, `rubber`, `wood`, `yard`, `other` | Nine finite fractions in [0, 1] summing to one, allowing rounding to four decimals. Use shares such as 0.25 for 25%. |

### 6.3 Using your own country-level projections

Supply all years of the selected SSP together. The composition adjustments
use the medians across the entire selected baseline group and all years in
that input. Filter to a single year **after** prediction if you need the
same medians as a three-year run. Duplicate country-years are rejected.

```python
from sustaincity_iagent import predict_msw_scenario

df = predict_msw_scenario(
    "CHN", "Scenario VIII", "SSP4",
    country_data_path="my_country_data.xlsx",
    sheet_name="projections",
    save_to="CHN_VIII_projections.xlsx",
)
df_2050 = df.loc[df["year"] == 2050]
```

## 7. Custom environments

Advanced users may wish to define their own RL environments, for example:

- to represent a specific city or region with customised technical options;
- to experiment with alternative intervention portfolios and constraints;
- to extend the framework to non-MSW applications within urban sustainability.

The framework is designed to accommodate such extensions with minimal changes.

### 7.1 Implementing a custom environment

To define a new environment, create a new module (e.g. `ENV_MYCITY.py`) following
the structure of the existing `ENV_*.py` files in `sustaincity_iagent.env`:

1. **Create a new file** (in your own project or as an extension of this package):

   ```text
   my_project/
     ENV_MYCITY.py
   ```

2. **Define an `MSWEnv` class** (or similarly structured class) inside `ENV_MYCITY.py`:

   - It should inherit from `gymnasium.Env` (or be API-compatible);
   - It must implement at least:
     - `__init__(self, data_file: str, reward_mode: str, ...)`;
     - `reset(self, *, seed=None, options=None) -> (obs, info)`;
     - `step(self, action) -> (obs, reward, terminated, truncated, info)`;
   - `reward_mode` is a string that determines which reward function is used  
     (e.g., `"carbon"`, `"carbon_cost"`, `"ssp4_weighted_multi"`, etc.).

3. (Optional but recommended) **Expose helper functions** for reporting:

   - `print_intervention_scheme()` – prints a human-readable description of
     the intervention portfolio (IP) structure;
   - `print_intervention_values(state: np.ndarray)` – prints the final IP values
     given a state vector.

   These functions are used by `train_msw_agent(print_details=True)` to produce
   post-training summaries.

You can inspect `ENV_CHN.py`, `ENV_US.py` etc. as concrete templates for how
to structure the observation space, action space, and reward logic.

### 7.2 Training with a custom environment

Once your custom environment module is implemented and importable, you can use
it with the high-level training API by specifying the `custom_env_module`
argument in `train_msw_agent`.

For example, suppose you have:

```text
my_project/
  ENV_MYCITY.py  # defines MSWEnv, print_intervention_scheme, print_intervention_values
  my_train_data.xlsx
```

In your training script:

```python
from sustaincity_iagent import train_msw_agent

model_path = train_msw_agent(
    archetype="CHN",                 # can still use an existing archetype tag
    ias="Scenario III",              # choose an IAS as usual
    train_data_path="my_train_data.xlsx",
    custom_env_module="ENV_MYCITY",  # dotted path to your custom module
    total_timesteps=150_000,
)
```

Under the hood:

- instead of `sustaincity_iagent.env.ENV_CHN.MSWEnv`, the framework imports
  `ENV_MYCITY.MSWEnv` as the environment class;
- all other logic (reward_mode handling, training loop, model saving) remains the same,
  as long as your `MSWEnv` constructor signature and `step`/`reset` methods match.

### 7.3 Prediction with custom environments

`custom_env_module` may name an importable module with a compatible `MSWEnv`.
It must accept the country inputs through `reset(options=...)`, expose
`max_steps`, return the 29 intervention coordinates at the start of each
observation, accept 29 action increments and support `close()`. For other
state or action layouts, use a separate prediction loop suited to the model.

## 8. Logging and reproducibility

The framework is designed to be compatible with standard RL logging and
reproducibility practices:

- **RL backend**  
  - Training uses `stable-baselines3.PPO`, which provides:
    - standard console logs (e.g., `rollout/ep_rew_mean`, `train/entropy_loss`);
    - support for integration with TensorBoard (if you enable it separately).

- **Metrics callback**  
  - `train_msw_agent` uses an internal callback (`SaveMetricsCallback`) to record
    selected metrics over time (e.g., timesteps, mean episode reward) and saves them
    to a CSV file under the chosen `output_dir`.
  - You can parse these CSV files to recreate training curves or perform
    post-hoc analysis of training dynamics.

- **Model saving**  
  - Trained agents are saved as `.zip` files using the standard Stable-Baselines3
    format (compatible with `PPO.load(...)`).
  - These model files can be loaded both via this package’s APIs and directly via
    `stable-baselines3` in your own scripts.

- **Reproducibility tips**  
  - Fix random seeds (e.g., via `numpy` and the RL backend) if you need strict
    replicability of a single run.
  - Use `python -m pip install -e .` when working from a cloned repository so that
    code and experiments remain synchronised.
  - When publishing results, we recommend:
    - archiving both code and data in a persistent repository (e.g., Zenodo);
    - documenting the exact `sustaincity-iagent` version (e.g., `v1.0.0`) and
      key hyperparameters.

---

## 9. Citation

If you use `SustainCity-IAgent-Framework`, the packaged IAgents, or derived
analyses in your work, please cite:

1. The **methodological paper1** describing the global MSW amounts:

   > Cao, Q. et al.  
   > *Expediting co-benefits of tailored municipal solid waste management strategies globally.*  
   > Nat. Sustain. 8, 1164–1176 (2025).

2. The **methodological paper2** describing the global MSW IAgents:

   > Cao, Q. et al.  
   > *To be completed*  
   > To be completed

3. The **code archive**:

   > Cao, Q.  
   > *SustainCity-IAgent-Framework: Sustainable City Intelligent-Agent Decision Framework* (v1.0.0).  
   > Zenodo. https://doi.org/10.5281/zenodo.17853494


---

## 10. License

This project is distributed under the **Apache License 2.0**.

In summary, this means you are free to:

- use the code for academic, non-commercial, and commercial purposes;
- modify and redistribute the code, including in derivative works;

Please refer to the `LICENSE` file in the repository for the full legal text.

---

## 11. Contact

For questions, suggestions, or bug reports, please:

- open an issue on the GitHub repository:  
  `https://github.com/Kirin-Ciao/SustainCity-IAgent-Framework/issues`

For enquiries specifically related to the scientific study or collaboration
opportunities, please contact: `caoql23@mails.jlu.edu.cn`
