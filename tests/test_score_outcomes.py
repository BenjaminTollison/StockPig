from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import score_outcomes as so  # noqa: E402


def bundle(pairs, singles=0, seed=3):
    rng = np.random.default_rng(seed)
    errors = rng.normal(0, 13, size=(pairs, 2))
    return SimpleNamespace(
        paired_residuals=pd.DataFrame(errors, columns=["home_residual", "away_residual"]),
        all_residuals=np.concatenate([errors.ravel(), rng.normal(0, 13, singles)]),
    )


class OutcomeTests(unittest.TestCase):
    def test_neither_side_of_a_neutral_bowl_has_an_edge(self):
        home, away, _ = so.game_probabilities(*so.game_outcomes(24.0, 24.0, so.both_ways(bundle(71))))
        self.assertAlmostEqual(home, away)

    def test_each_held_out_game_is_one_outcome(self):
        b = bundle(71)
        home, away = so.game_outcomes(20.4, 3.0, b)
        self.assertEqual(len(home), 71)
        errors = b.paired_residuals.to_numpy()
        for index in range(71):
            self.assertEqual(home[index], max(0, round(20.4 + errors[index, 0])))
            self.assertEqual(away[index], max(0, round(3.0 + errors[index, 1])))
        self.assertGreater((away == 0).sum(), 0)

    def test_few_pairs_use_every_combination(self):
        b = bundle(19, singles=2)
        home, away = so.game_outcomes(24, 21, b)
        expected = [
            (max(0, round(24 + h)), max(0, round(21 + a)))
            for h in b.all_residuals for a in b.all_residuals
        ]
        self.assertEqual(sorted(zip(home, away)), sorted(expected))
        self.assertEqual(len(home), 40 ** 2)

    def test_twenty_pairs_stay_paired(self):
        self.assertEqual(len(so.game_outcomes(24, 21, bundle(20))[0]), 20)

    def test_no_errors_is_an_error(self):
        with self.assertRaises(ValueError):
            so.game_outcomes(24, 21, bundle(0))

    def test_matches_random_draws(self):
        for pairs in (71, 12):
            b = bundle(pairs)
            home, away = so.game_outcomes(27.3, 22.8, b)
            rng = np.random.default_rng(1)
            n = 1_000_000
            if pairs >= 20:
                pick = b.paired_residuals.to_numpy()[rng.integers(0, pairs, n)]
                h, a = pick[:, 0], pick[:, 1]
            else:
                h, a = rng.choice(b.all_residuals, n), rng.choice(b.all_residuals, n)
            h = np.clip(np.rint(27.3 + h), 0, None)
            a = np.clip(np.rint(22.8 + a), 0, None)
            np.testing.assert_allclose(
                so.game_probabilities(home, away),
                (np.mean(h > a), np.mean(a > h), np.mean(h == a)), atol=0.002)
            drawn = pd.Series(h).value_counts(normalize=True)
            exact = so.score_distribution(home).set_index("Score")["Probability"]
            self.assertEqual(set(drawn.index), set(exact.index))
            np.testing.assert_allclose(drawn[exact.index], exact, atol=0.002)
            for q in (10, 90):
                self.assertEqual(so.score_percentile(home, q), np.percentile(h, q))

    def test_batch_equals_single_games(self):
        b = bundle(71)
        home, away = [30.1, 14.0, 0.0], [20.2, 14.0, 45.5]
        batch = np.array(so.game_probabilities_batch(*so.games_outcomes(home, away, b))).T
        for index in range(3):
            single = so.game_probabilities(*so.game_outcomes(home[index], away[index], b))
            np.testing.assert_array_equal(batch[index], single)
        np.testing.assert_allclose(batch.sum(axis=1), 1)

    def test_percentile_is_always_a_listed_score(self):
        scores = np.arange(0, 700, 10)  # 70 outcomes: 10% is exactly the 7th
        self.assertEqual(so.score_percentile(scores, 10), 60)
        self.assertEqual(so.score_percentile(scores, 90), 620)
        self.assertEqual(so.score_percentile([5], 10), 5)

    def test_final_scores_order_is_stable(self):
        result = so.likely_final_scores([7, 3, 3, 10], [0, 0, 0, 0], top_n=2)
        self.assertEqual(result.values.tolist(), [[0, 3, 0.5], [0, 7, 0.25]])

    def test_note_reports_the_real_sample(self):
        b = bundle(71)
        note = so.precision_note(b.paired_residuals, b.all_residuals)
        self.assertIn("71 held-out games", note)
        self.assertIn("12 points", note)


class ImportTests(unittest.TestCase):
    def test_the_core_imports_and_never_touches_pytorch(self):
        for name in ("predictor_core_gpu.py",):
            self.assertNotIn("torch", (ROOT / name).read_text(), name)
        done = subprocess.run(
            [sys.executable, "-c", "import predictor_core_gpu"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
