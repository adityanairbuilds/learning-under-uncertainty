import csv
import unittest
from pathlib import Path
from statistics import mean

results = Path(__file__).resolve().parent / "results"


def read(name):
    with (results / name).open() as file:
        return list(csv.DictReader(file))


class TestResults(unittest.TestCase):
    def test_trials(self):
        rows = read("runs.csv")
        self.assertEqual(len(rows), 1600)
        groups = {}
        for r in rows:
            groups.setdefault((r["scenario"], r["algorithm"]), set()).add(int(r["trial"]))
            self.assertTrue(0 <= int(r["reward"]) <= 2000)
            self.assertTrue(0 <= float(r["first_half_regret"]) <= 600)
            limit = 650 if r["scenario"] == "switching" else 600
            self.assertTrue(0 <= float(r["second_half_regret"]) <= limit)
            self.assertAlmostEqual(float(r["total_regret"]),
                                   float(r["first_half_regret"]) + float(r["second_half_regret"]))
            for key in ["early_second_best", "final_best"]:
                self.assertTrue(0 <= float(r[key]) <= 1)
        self.assertEqual(len(groups), 8)
        for trials in groups.values():
            self.assertEqual(trials, set(range(1, 201)))

    def test_same_start(self):
        rows = read("runs.csv")
        first = {(r["algorithm"], r["trial"]): r["first_half_regret"]
                 for r in rows if r["scenario"] == "stationary"}
        for r in rows:
            if r["scenario"] == "switching":
                self.assertEqual(r["first_half_regret"], first[r["algorithm"], r["trial"]])

    def test_summary_and_curves(self):
        runs = read("runs.csv")
        curves = read("curves.csv")
        summary = read("summary.csv")
        self.assertEqual(len(summary), 8)
        self.assertEqual(len(curves), 320)
        for s in summary:
            def matches(r):
                return r["scenario"] == s["scenario"] and r["algorithm"] == s["algorithm"]

            rows = [r for r in runs if matches(r)]
            points = [r for r in curves if matches(r)]
            self.assertEqual(len(rows), 200)
            self.assertEqual([int(p["end"]) for p in points], list(range(50, 2001, 50)))
            for metric in ["reward", "first_half_regret", "second_half_regret",
                           "total_regret", "early_second_best", "final_best"]:
                self.assertAlmostEqual(float(s[metric]), mean(float(r[metric]) for r in rows))
            self.assertAlmostEqual(float(points[-1]["cumulative_regret"]), float(s["total_regret"]))
            self.assertAlmostEqual(mean(float(p["best_choice_rate"]) for p in points[-5:]),
                                   float(s["final_best"]))
            last = 0
            for p in points:
                current = float(p["cumulative_regret"])
                self.assertGreaterEqual(current + 1e-9, last)
                last = current
                self.assertTrue(0 <= float(p["best_choice_rate"]) <= 1)


if __name__ == "__main__":
    unittest.main()
