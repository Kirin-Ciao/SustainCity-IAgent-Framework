# SustainCity intelligent agents for municipal solid waste management

Use the trained agents to predict intervention points (IPs) from national municipal solid waste (MSW) projections. This branch connects the [updated random forest projections](https://github.com/Kirin-Ciao/Tailored-Municipal-Solid-Waste-Management-Globally/tree/waw3-update) in **Supplementary Data 2** to the prediction workflow in **Supplementary Information (SI) Section 1.5.3**. The agents keep their trained weights when the projections change.

## Install this branch

Use a separate Python environment. The package requires Python 3.10 or later. The example below was checked with Python 3.12.10 on CPU.

```bash
git clone --single-branch --branch waw3-update https://github.com/Kirin-Ciao/SustainCity-IAgent-Framework.git
cd SustainCity-IAgent-Framework
python -m pip install -e . "numpy==2.0.2" "pandas==3.0.6" "openpyxl==3.1.5" "torch==2.8.0" "gymnasium==1.1.1" "stable-baselines3==2.7.0"
```

The [original package release](https://doi.org/10.5281/zenodo.17853494) is archived on Zenodo. Code is distributed under the [Apache 2.0 license](LICENSE).
