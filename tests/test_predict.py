"""Regression tests for the MSW prediction entry point. Run with unittest discovery."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from sustaincity_iagent import predict as api
from sustaincity_iagent._prediction_rules import (
    COMPONENTS, GROUPS, IP_NAMES, action_rule, case_seed, select_rule,
)


def sample(country="AAA", arch="CHN", year=2030):
    return {
        "iso3c": country, "baseline_mode": arch, "year": year, "total_mass": 1234567,
        **dict(zip(COMPONENTS, [0.30, 0.10, 0.05, 0.08, 0.13, 0.04, 0.07, 0.11, 0.12])),
    }


class PredictionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.infile = Path(directory.name) / "input.xlsx"
        self.outfile = Path(directory.name) / "results.xlsx"

    def predict(self, rows, arch="CHN", ias="Scenario I", ssp="SSP1", **options):
        pd.DataFrame(rows).to_excel(self.infile, sheet_name="example", index=False)
        return api.predict_msw_scenario(
            arch, ias, ssp, country_data_path=self.infile, sheet_name="example",
            save_to=self.outfile, **options,
        )

    def test_public_api_uses_row_inputs_full_episode_and_last_state(self):
        # A fixed action makes it possible to inspect every observation independently
        # of model saturation. Exercise the real packaged environment and Excel I/O.
        observed = []

        def predict(obs, deterministic):
            self.assertTrue(deterministic)
            observed.append(obs.copy())
            action = np.zeros(29, dtype=np.float32)
            action[1] = 0.02
            return action, None

        a = sample()
        b = {**sample("BBB", year=2040), "total_mass": 8765432, "food": 0.2, "glass": 0.2}
        with patch.object(api, "_load_model", return_value=Mock(predict=predict)):
            frame = self.predict([a, sample("CCC", "EU"), b], arch="chn", apply_comp_nudge=False)
        self.assertEqual(frame.country.tolist(), ["AAA", "BBB"])
        self.assertEqual(frame.year.tolist(), [2030, 2040])
        self.assertEqual(frame.steps.tolist(), [20, 20])
        self.assertEqual(len(observed), 40)
        for block, row in enumerate((a, b)):
            obs = observed[block * 20:(block + 1) * 20]
            self.assertAlmostEqual(obs[0][1], 0.4, places=6)
            for step, state in enumerate(obs):
                self.assertAlmostEqual(state[1], 0.4 + step * 0.02, places=5)
                self.assertEqual(state[-1], row["total_mass"])
                np.testing.assert_allclose(state[29:38], [row[k] for k in COMPONENTS], atol=1e-7)
        np.testing.assert_allclose(frame.IP2, 0.8, atol=1e-6)
        saved = pd.read_excel(self.outfile)
        self.assertEqual(len([k for k in saved if k.startswith("IP")]), 29)
        np.testing.assert_allclose(saved[list(IP_NAMES)], frame[list(IP_NAMES)], atol=1e-14)

    def test_both_early_stop_flags_and_cumulative_reward(self):
        for terminal in (True, False):
            with self.subTest(terminal=terminal):
                env = Mock(max_steps=20)
                model = Mock()
                model.predict.return_value = (np.zeros(29), None)
                env.reset.return_value = (np.zeros(39), {})
                env.step.side_effect = [
                    (np.full(39, 0.2), 3.0, False, False, {}),
                    (np.full(39, 0.4), -1.0, terminal, not terminal, {"total_cost": 12}),
                ]
                row = api._rollout(env, model, {}, 1000, action_rule("direct", {}, {}, None))
                self.assertEqual(model.predict.call_count, 2)
                self.assertEqual(row["total_reward"], 2.0)
                self.assertEqual(row["total_cost"], 12.0)
                self.assertEqual(row["steps"], 2)
                self.assertEqual(row["IP11_3"], 0.4)
                self.assertEqual(row["terminated"], terminal)
                self.assertEqual(row["truncated"], not terminal)

    def test_invalid_inputs_fail_before_policy_loading(self):
        row = sample()
        no_food = row.copy()
        del no_food["food"]
        invalid = [
            [no_food], [dict(row, food=np.nan)], [dict(row, metal=-0.1)],
            [dict(row, total_mass=0)], [dict(row, food=0.9)], [dict(row, year=2030.2)],
            [row, row], [sample(arch="US")],
        ]
        with patch.object(api, "_load_model") as load:
            for rows in invalid:
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    self.predict(rows)
            load.assert_not_called()

    def test_input_file_and_custom_model_selection(self):
        pd.DataFrame([sample()]).to_excel(self.infile, sheet_name="SSP1", index=False)
        before = self.infile.read_bytes()
        with self.assertRaisesRegex(ValueError, "different output"):
            api.predict_msw_scenario(
                "CHN", "Scenario I", "SSP1",
                country_data_path=self.infile, save_to=self.infile,
            )
        self.assertEqual(self.infile.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "use_builtin_agent=False"):
            self.predict([sample()], model_path="custom.zip")
        model_path = Path(api.__file__).parent / "IAgents" / "CHN" / "Scenario_I.zip"
        custom = self.predict([sample()], model_path=model_path, use_builtin_agent=False)
        self.assertEqual(int(custom.steps.iloc[0]), 20)

    def test_median_is_within_the_full_selected_group(self):
        rows = [
            {**sample(year=2030), "ssp": "SSP1"},
            {**sample(year=2040), "ssp": "SSP1", "food": 0.25, "glass": 0.15},
            {**sample(year=2050), "ssp": "SSP1", "food": 0.22, "glass": 0.18},
            {**sample("BBB", "EU"), "ssp": "SSP1"},
            {**sample(), "ssp": "SSP2"},
        ]
        with patch.object(api, "action_rule", wraps=action_rule) as rules:
            frame = self.predict(rows)
        self.assertEqual(len(frame), 3)
        self.assertEqual(rules.call_count, 3)
        for call in rules.call_args_list:
            self.assertEqual(call.args[2]["food"], 0.25)
        reverse = self.predict(rows[::-1])
        np.testing.assert_array_equal(frame[list(IP_NAMES)], reverse.iloc[::-1][list(IP_NAMES)])

    def test_permissive_alias_conditional_and_missing_models(self):
        with self.assertWarnsRegex(UserWarning, "unconfirmed"):
            frame = self.predict([sample(arch="PMM")], arch="permissive")
        self.assertEqual(frame.archetype.tolist(), ["Permissive"])
        self.assertTrue(frame.conditional.iloc[0])
        for ias in ("Scenario VII", "Scenario VIII"):
            with self.assertRaisesRegex(FileNotFoundError, "Permissive"):
                self.predict([sample(arch="Permissive")], arch="PMM", ias=ias)

    def test_real_policies_and_route_groups(self):
        for arch, ias, ssp, rule in (
            ("US", "Scenario I", "SSP1", "direct"),
            ("JPN", "Scenario I", "SSP1", "median"),
            ("EU", "Scenario V", "SSP1", "median"),
            ("IND", "Scenario VII", "SSP3", "ind_ssp3"),
            ("IND", "Scenario VIII", "SSP4", "ind_ssp4"),
        ):
            with self.subTest(arch=arch, ias=ias):
                frame = self.predict([sample(arch=arch)], arch, ias, ssp)
                row = frame.iloc[0]
                self.assertEqual(row.prediction_rule, rule)
                self.assertTrue(row.terminated or row.truncated)
                self.assertTrue(1 <= row.steps <= 20)
                ip = frame[list(IP_NAMES)].to_numpy(float)[0]
                self.assertTrue(((0 <= ip) & (ip <= 1)).all())
                for start, end in GROUPS:
                    self.assertAlmostEqual(ip[start:end].sum(), 1.0, places=6)
                if rule == "ind_ssp3":
                    self.assertTrue(np.all((ip[:2] >= 0.59499) & (ip[:2] <= 0.60001)))
                if rule == "ind_ssp4":
                    goals = np.random.default_rng(int(row.case_seed)).uniform(0.3, 0.6, 2)
                    np.testing.assert_allclose(ip[:2], goals, atol=1e-7)

    def test_study_replay_explicit_hash_and_eu_sheet(self):
        if sys.flags.hash_randomization:
            with self.assertRaisesRegex(ValueError, "PYTHONHASHSEED"):
                case_seed("AAA", 2030, True)
        else:
            self.assertEqual(case_seed("AAA", 2030, True), hash(("AAA", 2030)) & 0xFFFFFFFF)
        with patch.object(api, "case_seed", return_value=42):
            with patch.object(pd, "read_excel", wraps=pd.read_excel) as read:
                self.predict([sample(arch="EU")], arch="EU")
                self.predict([sample(arch="EU")], arch="EU", replay_study=True)
        self.assertEqual([c.kwargs["sheet_name"] for c in read.call_args_list],
                         ["example", "per_EU", "example", "per_CHN"])

    def test_study_rules_stay_in_scope(self):
        self.assertEqual(select_rule("EU", "Scenario VII", "SSP3", True), "median")
        self.assertEqual(select_rule("IND", "Scenario VII", "SSP1", True), "median")
        self.assertEqual(select_rule("IND", "Scenario VIII", "SSP4", False), "direct")
        obs = np.zeros(39)
        raw = np.zeros(29, dtype=np.float32)
        composition = {k: 0.1 for k in COMPONENTS}
        composition["glass"] = 0.2
        medians = dict.fromkeys(COMPONENTS, 0.1)
        adjust = action_rule("median", composition, medians, 123)
        a = adjust(obs, raw, 0)
        np.testing.assert_array_equal(a, adjust(obs, raw, 19))
        noise = np.random.default_rng(123).normal(0, 0.01, 29)
        expected = np.zeros(29)
        expected[10:12] = (0.0096, -0.0096)
        np.testing.assert_allclose(a - noise, expected, atol=1e-9)
        np.testing.assert_array_equal(raw, np.zeros(29))


if __name__ == "__main__":
    unittest.main()
