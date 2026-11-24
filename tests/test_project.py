"""Regression checks for fixed-budget ranking and the approval state machine."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from evaluate import add_scores, new_policy, select_queue
from review_store import ReviewStore


class QueueTests(unittest.TestCase):
    def setUp(self):
        vectors = []
        for index in range(20):
            p = np.zeros(77)
            p[16], p[3], p[4] = ((.6, .3, .1) if index == 0 else
                                    (.31, .36, .33) if index == 1 else (.05, .8, .15))
            vectors.append(p)
        base = pd.DataFrame({"event_id": [f"event-{i:02d}" for i in range(20)],
                             "predicted_label": [int(p.argmax()) for p in vectors],
                             "probabilities": vectors})
        self.policy = new_policy({"manifest_sha256": "demo", "priority_labels": [16]}, "baseline")
        self.rows = add_scores(base, self.policy)

    def test_every_ranking_uses_same_cap_and_eligible_pool(self):
        for method in ("Security-aware", "Uncertainty only", "Random"):
            selected = select_queue(self.rows, self.policy, method, .5, 6000)
            self.assertEqual(len(selected), 10)
            self.assertTrue(selected["eligible"].all())
            self.assertTrue(selected["event_id"].is_unique)

    def test_security_exploration_is_reproducible_after_input_shuffle(self):
        expected = select_queue(self.rows, self.policy, "Security-aware", .5, 6000)
        shuffled = self.rows.sample(frac=1, random_state=42)
        actual = select_queue(shuffled, self.policy, "Security-aware", .5, 6000)
        self.assertEqual(actual["event_id"].tolist(), expected["event_id"].tolist())
        self.assertEqual(actual.iloc[0]["event_id"], "event-01")
        self.assertEqual(actual["queue_reason"].eq("Exploration draw").sum(), 1)

    def test_zero_slot_queue(self):
        self.assertTrue(select_queue(self.rows, self.policy, "Random", 0, 6000).empty)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "review.sqlite3"
        self.store = ReviewStore(self.path)
        self.batch = self.store.create_job("replay", "Demo reviewer")
        self.store.start(self.batch)
        self.store.finish(self.batch, {"rows": 1}, [{
            "event_id": "case", "batch_id": self.batch, "message_id": "demo-001",
            "model_version": "baseline", "predicted_label": 25,
        }])

    def test_approval_requires_separate_actor_and_persists(self):
        self.store.record("case", "propose", "Reviewer", "Reported card compromise", 22)
        self.assertEqual(self.store.approved(), [])
        with self.assertRaises(ValueError):
            self.store.record("case", "approve", "reviewer", "Unable to approve own proposal.")
        self.store.record("case", "approve", "Approver", "Accepted.")
        reopened = ReviewStore(self.path)
        self.assertEqual(reopened.batch_states(self.batch), {"case": "approve"})
        self.assertEqual(reopened.approved()[0]["label"], 22)
        self.assertEqual([row["action"] for row in reopened.decisions()], ["approve", "propose"])

    def test_cannot_record_decision_again_after_approval(self):
        self.store.record("case", "propose", "Reviewer", "Reported card compromise", 22)
        self.store.record("case", "approve", "Approver", "Accepted.")
        with self.assertRaises(ValueError):
            self.store.record("case", "approve", "Second approver", "Duplicate.")

    def test_one_active_job_and_retrain_snapshot_once(self):
        params = {"corrections": [{"approval_id": 1}]}
        retrain = self.store.create_job("retrain", "Approver", params)
        with self.assertRaises(ValueError):
            self.store.create_job("retrain", "Approver", params)
        self.store.start(retrain)
        with self.assertRaises(ValueError):
            self.store.start(retrain)
        self.assertEqual(self.store.job(retrain)["status"], "running")
        self.store.finish(retrain, {"candidate": "candidate-1"})
        with self.assertRaises(ValueError):
            self.store.create_job("retrain", "Approver", params)


if __name__ == "__main__":
    unittest.main()
