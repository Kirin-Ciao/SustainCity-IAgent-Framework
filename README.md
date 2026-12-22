# Sensitivity experiments

- [Policy benchmark](policy_benchmark.py) compares PPO and NSGA-II configurations on emissions, cost, net energy and resource recovery under identical routing constraints.
- [Material credit sensitivity](material_credits.py) scales seven substitution credits with grid intensity and compares standardized climate-benefit slopes and pathway rankings.
- [Process uncertainty](process_uncertainty.py) tests rank stability by applying the same Monte Carlo draw of biogas yield, compost yield and plastic capture to every pathway.

Import each module and call `run()` with your own arrays. Requires Python 3.10+ and NumPy.
