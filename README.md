# SustainCity intelligent agents for municipal solid waste management

Use the trained agents to predict intervention points (IPs) from national municipal solid waste (MSW) projections. This branch connects the [updated random forest projections](https://github.com/Kirin-Ciao/Tailored-Municipal-Solid-Waste-Management-Globally/tree/waw3-update) in **Supplementary Data 2** to the prediction workflow in **Supplementary Information (SI) Section 1.5.3**. The agents keep their trained weights when the projections change.

## Install this branch

Use a separate Python environment. The package requires Python 3.10 or later. The example below was checked with Python 3.12.10 on CPU.

```bash
git clone --single-branch --branch waw3-update https://github.com/Kirin-Ciao/SustainCity-IAgent-Framework.git
cd SustainCity-IAgent-Framework
python -m pip install -e . "numpy==2.0.2" "pandas==3.0.6" "openpyxl==3.1.5" "torch==2.8.0" "gymnasium==1.1.1" "stable-baselines3==2.7.0"
```

## Run ACP I with Supplementary Data 2

Place `Supplementary_Data_2.xlsx` in the repository root. Save the following as `example.py` in the same directory. Run it in a fresh working directory if you already have files named `SSP1_inputs.xlsx` or `CHN_I_SSP1.xlsx`.

The example uses the CHN archetype. It reads baseline assignments from the historical sheet and annual masses from the SSP1 sheet. Column F gives the total in tonnes per year. Divide columns G–O by this total to obtain nine shares that sum to one. Keep all three projection years together because the prediction rules use group medians across years.

```python
from pathlib import Path
import numpy as np
import pandas as pd
from sustaincity_iagent import predict_msw_scenario

source = Path("Supplementary_Data_2.xlsx")
ssp = "SSP1"
fractions = "food glass metal paper plastic rubber wood yard other".split()

history = pd.read_excel(source, sheet_name="Historical sample data",
                        usecols=["iso3c", "archetype(2020)"])
assignment = history.dropna().drop_duplicates().set_index("iso3c")["archetype(2020)"]
assert assignment.index.is_unique and len(assignment) == 171

data = pd.read_excel(source, sheet_name=ssp, usecols="A:O").dropna(subset=["iso3c"])
data = data.rename(columns={"total-sum": "total_mass"})
data["archetype"] = data["iso3c"].map(assignment)
assert data["archetype"].notna().all() and (data["total_mass"] > 0).all()
assert not data.duplicated(["iso3c", "year"]).any()
assert data.groupby("year").size().to_dict() == {2030: 171, 2040: 171, 2050: 171}
data[fractions] = data[fractions].div(data["total_mass"], axis=0)
assert np.allclose(data[fractions].sum(axis=1), 1.0)

inputs = Path(f"{ssp}_inputs.xlsx")
data.to_excel(inputs, sheet_name=ssp, index=False)
result = predict_msw_scenario(
    archetype="CHN", ias="Scenario I", ssp=ssp,
    country_data_path=str(inputs), replay_study=True,
    save_to="CHN_I_SSP1.xlsx",
)
print(result.loc[result["year"] == 2050, ["iso3c", "year", "IP1", "IP2"]].head())
```

Set the hash seed before Python starts. On macOS or Linux, run `PYTHONHASHSEED=0 python example.py`. In PowerShell, run the following commands.

```powershell
$env:PYTHONHASHSEED = "0"
python example.py
```

The example prepares 513 country–year inputs for SSP1. It then evaluates 46 countries assigned to CHN over three years, giving 138 rows in `CHN_I_SSP1.xlsx`. Each row contains 29 final IP values, from `IP1` to `IP11_3`, along with the inputs and episode diagnostics. Filter by year **after** prediction.

## Choose a portfolio

Match the agent-configured portfolio (ACP) to its Shared Socioeconomic Pathway (SSP) as in Supplementary Table 6. Change `ssp`, `ias`, `archetype` and `save_to` together when adapting the example.

| Portfolio | `ias` argument | SSP sheet |
| --- | --- | --- |
| ACP I–VI | `Scenario I` through `Scenario VI` | `SSP1` |
| BAU | No agent | `SSP2` |
| ACP VII | `Scenario VII` | `SSP3` |
| ACP VIII | `Scenario VIII` | `SSP4` |
| ACP IX | `Scenario IX` | `SSP5` |

The [52 trained policies](sustaincity_iagent/IAgents/) cover `JPN`, `EU`, `US`, `CHN`, `IND` and `Permissive`. There is no Permissive agent for ACP VII or VIII. For ACP S1–S3, see the [alternative primary objectives branch](https://github.com/Kirin-Ciao/SustainCity-IAgent-Framework/tree/alternative-primary-objectives).

## Interpret the results

[Prediction](sustaincity_iagent/predict.py) starts each episode with the supplied mass and composition. The agent proposes increments, and the [environment](sustaincity_iagent/env/) applies feasibility constraints. The IP columns record the final state.

The example reconstructs the study's prediction settings with `replay_study=True`. This uses the historical country–year seed rule and the `per_CHN` parameter sheet used in the EU prediction script. For new applications, the default uses a stable country–year seed and `per_EU` for EU. The [prediction rules](sustaincity_iagent/_prediction_rules.py) use direct actions for US and specific constraints for IND under ACP VII and VIII. The historical Permissive rule could not be confirmed, so the package flags estimates using the common rule as `conditional=True`.

The example covers agent inference. To update portfolio outcomes, changes between runs with the earlier and revised projections were applied to the previous estimates. The reported results also depend on life cycle accounting and the alignment assumptions. Use **Supplementary Data 4–6** for those results and **Supplementary Data 8** for the per-tonne outcomes in Fig. 5. The episode diagnostics alone cannot reproduce these tables. Net energy output is energy produced minus energy supplied.

## Use other inputs or train an agent

For new projections, follow the example's input schema and supply `country_data_path`. The bundled [country workbook](sustaincity_iagent/data/country_data.xlsx) illustrates the earlier projections. The [training workbook](sustaincity_iagent/data/train_data.xlsx) supplies environment parameters.

To train a separate proximal policy optimization (PPO) agent, use the [training function](sustaincity_iagent/train.py) described in SI Section 3.

```python
from sustaincity_iagent import train_msw_agent

model = train_msw_agent(
    archetype="CHN", ias="Scenario I", total_timesteps=200_000,
    output_dir="trained_CHN_I", print_summary=False,
)
```

To use the saved policy, pass `use_builtin_agent=False` and `model_path=model` to `predict_msw_scenario` and leave `replay_study` at its default of `False`. See the [package guide](https://github.com/Kirin-Ciao/SustainCity-IAgent-Framework/tree/MSW) for custom environments and reward functions.

The [original package release](https://doi.org/10.5281/zenodo.17853494) is archived on Zenodo. Code is distributed under the [Apache 2.0 license](LICENSE).
