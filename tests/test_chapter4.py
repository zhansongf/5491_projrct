"""CPU regression checks for the thesis reference and episode accounting."""

import csv
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chapter4 as ch


class ReportTests(unittest.TestCase):
    """Exercise published arithmetic separately from simulated test inputs."""

    def test_reference(self):
        """Check reported success means and reductions without running inference."""
        rates = ch.reference_table("success.csv", ch.SUITES)
        self.assertEqual({k: np.mean(v) for k, v in rates.items()}, {
            "baseline": 77.25, "full_06": 67.5, "pose_03": 77.25, "pose_06": 77.75, "pose_09": 76,
        })
        metrics = ch.reference_table("episode.csv", ["D", "B"])
        self.assertEqual([round(100 * (a - b) / a, 2) for a, b in
                          zip(metrics["baseline"], metrics["pose_06"])], [7.51, 4.25])

    def test_boundary(self):
        """An impulse at step 10 contributes once to B and gripper changes never enter D."""
        actions = np.zeros((12, 7))
        actions[10:, :2] = [3, 4]
        actions[1:, 6] = 1
        delta, boundary = ch.differences({"actions": actions, "n_action_steps": 10})
        self.assertAlmostEqual(delta.mean(), 5 / 11)
        self.assertEqual(boundary.tolist(), [5])

    def test_matched_analysis(self):
        """Exercise all five conditions and plotting with temporary synthetic episodes."""
        def fake_run(folder):
            """Create one simple step change per episode without using a robot."""
            mode, gamma = ch.MODES[folder.name][:2]
            ep = dict(mode=mode, gamma=gamma, success=True, n_action_steps=10,
                      actions=[[0] * 7] * 10 + [[1] + [0] * 6])
            return dict.fromkeys(itertools.product(ch.SUITES, range(10), range(1000, 1010)), ep)

        with TemporaryDirectory() as tmp, patch.object(ch, "read_run", fake_run):
            root = Path(tmp)
            info = {"per_group": {s: {"n_episodes": 100, "pc_success": 100} for s in ch.SUITES}}
            for name in ch.MODES:
                folder = root / name / "eval"
                folder.mkdir(parents=True)
                (folder / "eval_info.json").write_text(json.dumps(info), encoding="utf-8")
            scores, metrics = ch.recompute(root, root, 1000)
            self.assertEqual(scores["pose_09"], [100] * 4)
            self.assertEqual(metrics["baseline"], [0.1, 1.0])
            self.assertEqual(len(list(root.glob("*.png"))), 4)
            with (root / "summary.csv").open(encoding="utf-8") as src:
                self.assertEqual(len(list(csv.DictReader(src))), 25)
            with patch.object(ch, "read_run", return_value={}):
                with self.assertRaises(ValueError):
                    ch.recompute(root, root, 1000)


if __name__ == "__main__":
    unittest.main()
