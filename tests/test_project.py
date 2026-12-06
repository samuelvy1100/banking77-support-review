"""Regression checks for fixed-budget ranking and the approval state machine."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from banking77.evaluation.evaluate import add_scores, new_policy, select_queue
from banking77.review.review_store import APPROVAL_CONFIRMATION, DECISION_REASONS, ReviewStore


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
        self.record("propose", "Reviewer", "Reviewer", corrected_label=22)
        proposal = self.store.decisions("case")[0]["id"]
        self.assertEqual(self.store.approved(), [])
        with self.assertRaises(ValueError):
            self.record("approve", "reviewer", "Approver", proposal_id=proposal)
        self.record("approve", "Approver", "Approver", proposal_id=proposal)
        reopened = ReviewStore(self.path)
        self.assertEqual(reopened.batch_states(self.batch), {"case": "approve"})
        self.assertEqual(reopened.approved()[0]["label"], 22)
        self.assertEqual(reopened.approved()[0]["proposal_id"], proposal)
        self.assertEqual([row["action"] for row in reopened.decisions()], ["approve", "propose"])

    def test_cannot_record_decision_again_after_approval(self):
        self.record("propose", "Reviewer", "Reviewer", corrected_label=22)
        proposal = self.store.decisions("case")[0]["id"]
        self.record("approve", "Approver", "Approver", proposal_id=proposal)
        with self.assertRaises(ValueError):
            self.record("approve", "Second approver", "Approver")

    def test_approval_requires_the_text_match_confirmation(self):
        self.record("propose", "Reviewer", "Reviewer", corrected_label=22)
        proposal = self.store.pending_approvals()[0]["proposal_id"]
        for reason in (None, "Proposal matches routing guidance"):
            with self.assertRaisesRegex(ValueError, "Confirm that the ticket text matches"):
                self.store.record("case", "approve", "Approver", reason, proposal_id=proposal,
                                  role="Approver")
        self.assertEqual(self.store.approved(), [])
        self.record("approve", "Approver", "Approver", proposal_id=proposal)
        decision = self.store.decisions("case")[0]
        self.assertEqual(decision["reason"], APPROVAL_CONFIRMATION)
        self.assertEqual(decision["predicted_label"], 25)
        self.assertEqual(decision["corrected_label"], 22)

    def test_stale_approval_cannot_resolve_a_replacement_proposal(self):
        self.record("propose", "Reviewer A", "Reviewer", corrected_label=22)
        first = self.store.pending_approvals()[0]["proposal_id"]
        another_session = ReviewStore(self.path)
        another_session.record("case", "reject", "Approver B", DECISION_REASONS["reject"][0],
                               proposal_id=first, role="Approver")
        another_session.record("case", "propose", "Reviewer C", DECISION_REASONS["propose"][0], 16, role="Reviewer")
        with self.assertRaisesRegex(ValueError, "proposal changed"):
            self.record("approve", "Approver A", "Approver", proposal_id=first)
        second = self.store.pending_approvals()[0]["proposal_id"]
        self.record("approve", "Approver A", "Approver", proposal_id=second)
        self.assertEqual(self.store.approved()[0]["label"], 16)

    def test_adjusted_intent_is_a_new_proposal_for_a_separate_approver(self):
        self.record("propose", "Reviewer A", "Reviewer", corrected_label=22)
        original = self.store.pending_approvals()[0]["proposal_id"]
        with self.assertRaisesRegex(ValueError, "different intent"):
            self.record("adjust", "Approver A", "Approver", corrected_label=22, proposal_id=original)
        with self.assertRaisesRegex(ValueError, "different demo identity"):
            self.record("adjust", "reviewer a", "Approver", corrected_label=16, proposal_id=original)
        self.record("adjust", "Approver A", "Approver", corrected_label=16, proposal_id=original, notes="Rechecked text")
        adjusted = self.store.pending_approvals()[0]["proposal_id"]
        self.assertNotEqual(original, adjusted)
        self.assertEqual(self.store.approved(), [])
        self.assertEqual(self.store.decisions("case")[0]["proposal_id"], original)
        self.assertEqual(self.store.decisions("case")[0]["notes"], "Rechecked text")
        with self.assertRaisesRegex(ValueError, "different demo identity"):
            self.record("approve", "Approver A", "Approver", proposal_id=adjusted)
        self.record("approve", "Approver B", "Approver", proposal_id=adjusted)
        self.assertEqual(self.store.approved()[0]["label"], 16)

    def test_requires_role_appropriate_action_reason_and_name_but_notes_are_optional(self):
        with self.assertRaisesRegex(ValueError, "unavailable for your role"):
            self.record("confirm", "Demo approver", "Approver")
        with self.assertRaisesRegex(ValueError, "operator name"):
            self.record("confirm", " ", "Reviewer")
        with self.assertRaisesRegex(ValueError, "Select a reason"):
            self.store.record("case", "confirm", "Demo reviewer", None, role="Reviewer")
        with self.assertRaisesRegex(ValueError, "100 characters"):
            self.record("confirm", "Demo reviewer", "Reviewer", notes="a" * 101)
        self.record("propose", "Demo reviewer", "Reviewer", corrected_label=16, notes="a" * 100)
        row = self.store.decisions("case")[0]
        with self.assertRaisesRegex(ValueError, "unavailable for your role"):
            self.record("approve", "Another reviewer", "Reviewer", proposal_id=row["id"])
        self.record("reject", "Demo approver", "Approver", proposal_id=row["id"])
        self.assertEqual(len(row["notes"]), 100)
        self.assertEqual(self.store.decisions("case")[0]["notes"], "")

    def record(self, action, actor, role, **details):
        self.store.record("case", action, actor, DECISION_REASONS[action][0], role=role, **details)

    def test_snapshot_and_queue_scope_survive_reopen(self):
        batch = self.store.create_job("replay", "Reviewer")
        self.store.start(batch)
        tickets = [{"event_id": event, "batch_id": batch, "message_id": event,
                    "model_version": "baseline", "predicted_label": 25} for event in ("inside", "outside")]
        entry = {"event_id": "inside", "queue_position": 1, "queue_reason": "Priority alternatives"}
        snapshot = {"slots": 1, "queue": [entry]}
        self.store.finish(batch, {"rows": 2}, tickets, snapshot=snapshot)
        for event in ("inside", "outside"):
            self.store.record(event, "confirm", "Reviewer", DECISION_REASONS["confirm"][0], role="Reviewer")
        reopened = ReviewStore(self.path)
        self.assertEqual(reopened.batch_snapshot(batch), snapshot)
        self.assertEqual(reopened.decisions("inside")[0]["review_scope"], "queue")
        self.assertEqual(reopened.decisions("outside")[0]["review_scope"], "outside_queue")
        self.assertIsNone(reopened.batch_snapshot(self.batch))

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
