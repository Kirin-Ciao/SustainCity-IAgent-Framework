# Paired single-step MSW inference

Two entry points exercise the same frozen agents. No training or change to the original entry point is required. The method does not select a preferred variant. Run from the repository root with the dependencies of the MSW branch. The validation environment used stable-baselines3 2.7.0, Gymnasium 1.1.1 and CPU inference with PyTorch 2.8.0.

    python -m unittest waw3_inference.test_pair
    python -m waw3_inference.run A_random_reset cases.csv out_a.csv --registry REGISTRY --seed 42
    python -m waw3_inference.run B_fixed_input cases.csv out_b.csv --registry REGISTRY --seed 42

Supply the validated alternative_product_registry.json from sustaincity_iagent/data on the separate alternative-primary-objectives branch as REGISTRY. Its digest and that of train_data.xlsx must match sources.json. No additional policy archive, product registry, raw data or process inventory is included here.

## Inputs and behavior

The CSV contains iso3, year, ssp, acp, alignment, strength, policy_arch, eval_arch, total_mass, food, glass, metal, paper, plastic, rubber, wood, yard and other. Use ISO3 keys, years 2030, 2040 or 2050 and HA (1.0), MA (0.6, 0.8 or 1.0 according to the relevant mapping) or LA (0.6). Use ACP I through ACP IX and exact archetype codes CHN, EU, IND, JPN, Permissive, US. The first six use SSP1 and the last three use SSP3, SSP4, SSP5 respectively. Supply complete applicable rows only. There is no Permissive model for VII or VIII. BAU is a separate fixed configuration. Supplementary pathways use the separate fixed 1 t, multi-step implementation and do not traverse these two entry points.

A assigns the supplied country values, then calls reset without options. This resamples composition and mass. Its returned observed fields describe that draw. The composition nudge can still use the original food share. B validates a complete finite nine-part composition, positive mass and fractional units, supplies reset options, and checks the observed state after reset and step. Both retain the single deterministic action, nudge and projection. The regular B observation uses national annual tonnes and may greatly exceed the training range of 0.5 to 2 tonnes. Treat that as a domain limitation. It is not rescaled here.

For A, use identical eligible keys in each paired dataset. The order is ACP I to IX, alphabetical policy archetype, year and ISO3. A continuous NumPy random stream is initialized once per run. Suggested predeclared comparison streams are 42, 1729, 2020, 2024 and 2607. One decision can be shared across alignments. A subset has a different stream position from a full run.

## Common static evaluation

Both variants apply the resulting IPs to the original national composition, independently of the actual decision observation. The 31 primary routes include the 30/70 uncontrolled split and a landfill destination for sorted Other. The independent calculation combines the original process and transport matrix, product-level energy, material yields, revenues and the validated route cost contract. Raw net outcomes are multiplied once by the supplied implementation factor for adjusted outcomes. Multiplication by annual tonnes occurs once. Units are kg CO2 equivalent, 2020 USD, MJ of input minus output, and kg of recovered material, per tonne or per year. Electricity remains static. No random-state diagnostic is treated as a national total.
