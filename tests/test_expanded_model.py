"""Check queue parity and the frozen comparison criteria."""
import unittest

import numpy as np
import pandas as pd

from banking77.evaluation.evaluate import add_scores, new_policy, select_queue, summarize
from banking77.evaluation.expanded_evaluate import assess, qualifies, queue_indices


class ExpandedEvaluationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6000)
        probabilities = rng.dirichlet(np.ones(77), size=640)
        self.names = [f"Intent {i}" for i in range(77)]
        self.policy = new_policy({"manifest_sha256": "test", "priority_labels": [0, 1, 2]}, "baseline")
        self.rows = add_scores(pd.DataFrame({
            "event_id": [f"event-{i:04}" for i in range(len(probabilities))],
            "probabilities": list(probabilities), "predicted_label": probabilities.argmax(axis=1),
            "label": np.arange(len(probabilities)) % 77, "group_id": np.arange(len(probabilities)) // 8,
        }), self.policy).sample(frac=1, random_state=42).reset_index(drop=True)

    def test_batch_evaluator_preserves_queue_order_and_yield(self):
        original = summarize(self.rows, self.policy, self.names)
        for method in ("Security-aware", "Uncertainty only", "Random"):
            queues = queue_indices(self.rows, self.policy, method)
            for seed, selected in zip(self.policy["seeds"], queues):
                queue = select_queue(self.rows, self.policy, method, self.policy["review_budget"], seed)
                self.assertEqual(self.rows.loc[selected, "event_id"].tolist(), queue["event_id"].tolist())
            earlier = next(row for row in original["queue_comparison"]
                           if row["policy"] == method and row["budget"] == self.policy["review_budget"])
            result = assess(self.rows, self.policy, method, by_source=False)["overall"]
            self.assertEqual(result["priority_misses_caught_mean"], earlier["mean_caught"])
            self.assertAlmostEqual(result["macro_f1"], original["macro_f1"])
            self.assertEqual(result["priority_misses_before_review"], original["security_misses"])
            self.assertEqual(result["reviews_mean"], earlier["reviews"])

    def test_gates_require_improvement_without_regressions(self):
        incumbent = {"priority_misses_remaining_per_1000": 5, "macro_f1": .8, "routine_routed_to_priority": 2}
        better = {**incumbent, "priority_misses_remaining_per_1000": 4}
        self.assertTrue(qualifies(better, incumbent))
        self.assertFalse(qualifies(incumbent, incumbent))
        self.assertFalse(qualifies({**better, "macro_f1": .78}, incumbent))
        self.assertFalse(qualifies({**better, "routine_routed_to_priority": 3}, incumbent))


if __name__ == "__main__":
    unittest.main()
