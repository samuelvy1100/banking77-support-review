"""Regression tests for grouping, historical exposure and release integrity."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import pandas as pd

from banking77.data.eda import PRIORITY, normalize
from banking77.data.expanded_split import (assign_groups, canonical_core, checksum, connect_wordings,
                            core_index, find_cores, index_release, verify)
from scipy.cluster.hierarchy import DisjointSet


class SplitTests(unittest.TestCase):
    def test_wrappers_and_word_boundaries(self):
        core = canonical_core("Hi there, I can’t find my card. Can you help?")
        index = core_index([core])
        self.assertEqual(find_cores(index, normalize("Please help! I can't find my card.")), {core})
        self.assertFalse(find_cores(index, normalize("I can't find my cardigan.")))

    def test_old_groups_and_contained_originals_link_transitively(self):
        ref = pd.DataFrame({"anchor": ["my card has gone missing", "the card is lost today"],
                            "group_id": ["old-group", "old-group"]})
        core = "please help my card has gone missing"
        graph, _, contained = connect_wordings(ref, {core})
        self.assertTrue(graph.connected(core, "the card is lost today"))
        self.assertEqual(len(contained), 1)

    def test_unresolved_synthetic_stops_the_freeze(self):
        ref = pd.DataFrame(columns=["source", "text", "label", "anchor", "split"])
        for phrase in ["a different question", "request one and request two"]:
            with self.subTest(phrase=phrase), TemporaryDirectory() as temp:
                path = Path(temp) / "messages.csv"
                pd.DataFrame([{"text": phrase, "label": 1, "source": "synthetic_v3"}]).to_csv(
                    path, index=False)
                cores = {"request one", "request two"}
                with self.assertRaisesRegex(ValueError, "Unresolved synthetic request"):
                    index_release(path, ref, cores, DisjointSet(cores))

    def test_test_precedence_and_priority_coverage_are_order_independent(self):
        data = [{"label": label, "anchor": f"{label}/{n}", "baseline_split": None}
                for label in PRIORITY for n in range(3)]
        rows = pd.DataFrame(data + [{"label": 0, "anchor": "shared", "baseline_split": "fit"}])
        ref = pd.DataFrame({"anchor": ["shared", "shared"], "split": ["test", "fit"]})
        mapping = {w: w for w in rows.anchor}
        first = assign_groups(rows.copy(), ref, mapping)
        second = assign_groups(rows.sample(frac=1, random_state=8), ref, mapping)
        pd.testing.assert_series_equal(first.split, second.split.sort_index())
        shared = first.loc[first.anchor == "shared"].iloc[0]
        self.assertEqual(shared.split, "test")
        self.assertTrue(shared.baseline_fit_group)
        for label in PRIORITY:
            self.assertEqual(set(first.loc[first.label == label, "split"]), {"fit", "validation", "test"})

    def test_modified_manifest_rejected_before_use(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "manifest.parquet"
            path.write_bytes(b"frozen")
            lock = root / "lock.json"
            lock.write_text(json.dumps({"manifest_sha256": checksum(path)}))
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify(root, lock)
