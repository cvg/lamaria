import re
import tempfile
import unittest
from pathlib import Path

import evaluate_wrt_control_points
from evaluate_wrt_pgt import run
from lamaria.eval.pgt_evaluation import estimate_alignment_wrt_pgt
from lamaria.structs.sparse_eval import SparseEvalResult
from lamaria.structs.trajectory import Trajectory, associate_trajectories
from tests.synthetic_scene import (
    NUM_FRAMES,
    SyntheticScene,
    assert_sim3d_close,
)

RECALL_PATTERN = re.compile(r"Pose Recall @ ([0-9.]+)m: ([0-9.]+)")


class PgtEvaluationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.scene = SyntheticScene()
        self.ground_truth = self.scene.write_ground_truth(
            self.directory / "gt.txt"
        )

    def recall(self, estimate: Path, alignment: Path) -> dict[float, float]:
        with self.assertLogs("lamaria", level="INFO") as logs:
            self.assertTrue(run(estimate, self.ground_truth, alignment))
        found = RECALL_PATTERN.findall("\n".join(logs.output))
        self.assertEqual(len(found), 2)
        return {float(threshold): float(value) for threshold, value in found}

    def test_recall_is_the_fraction_of_ground_truth_covered_by_the_estimate(
        self,
    ):
        # The alignment the control point evaluation would have produced.
        alignment = self.directory / "sparse_eval_result.npy"
        SparseEvalResult(
            alignment=self.scene.topo_from_est, cp_summary={}
        ).save_as_npy(alignment)

        cases = [
            (None, 100.0),
            (range(NUM_FRAMES // 2), 50.0),
            (range(0, NUM_FRAMES, 4), 25.0),
        ]
        for indices, expected in cases:
            with self.subTest(indices=indices):
                estimate = self.scene.write_estimate(
                    self.directory / "estimate.txt", indices=indices
                )
                self.assertEqual(
                    self.recall(estimate, alignment),
                    {1.0: expected, 5.0: expected},
                )

    def test_missing_alignment_falls_back_to_aligning_with_the_pgt(self):
        # The control point evaluation saves no alignment when too few
        # control points were triangulated. The estimate is then aligned to
        # the pGT itself and keeps the recall of the part it covers.
        alignment = self.directory / "sparse_eval_result.npy"
        SparseEvalResult(alignment=None, cp_summary={}).save_as_npy(alignment)

        cases = [
            (None, 100.0),
            (range(NUM_FRAMES // 2), 50.0),
            (range(NUM_FRAMES // 4), 25.0),
        ]
        for indices, expected in cases:
            with self.subTest(indices=indices):
                estimate = self.scene.write_estimate(
                    self.directory / "estimate.txt", indices=indices
                )
                self.assertEqual(
                    self.recall(estimate, alignment),
                    {1.0: expected, 5.0: expected},
                )

        # Fewer than three poses cannot be aligned: the evaluation fails.
        estimate = self.scene.write_estimate(
            self.directory / "estimate.txt", indices=range(2)
        )
        with self.assertLogs("lamaria", level="ERROR") as logs:
            self.assertFalse(run(estimate, self.ground_truth, alignment))
        self.assertIn("pGT alignment failed", "\n".join(logs.output))

    def test_pgt_alignment_recovers_the_similarity_transform(self):
        estimate = Trajectory.load_from_file(
            self.scene.write_estimate(
                self.directory / "estimate.txt", indices=range(NUM_FRAMES // 4)
            ),
            invert_poses=False,
        )
        ground_truth = Trajectory.load_from_file(
            self.ground_truth, invert_poses=False
        )
        estimate, ground_truth = associate_trajectories(estimate, ground_truth)
        assert_sim3d_close(
            self,
            estimate_alignment_wrt_pgt(estimate, ground_truth),
            self.scene.topo_from_est,
            atol=1e-6,
        )

    def test_alignment_saved_by_the_control_point_evaluation_is_consumed(
        self,
    ):
        estimate = self.scene.write_estimate(self.directory / "estimate.txt")
        output = self.directory / "eval_cp"
        self.assertTrue(
            evaluate_wrt_control_points.run(
                estimate,
                self.scene.write_control_points(self.directory / "cp.json"),
                self.scene.write_calibration(self.directory / "calib.json"),
                output,
            )
        )
        self.assertEqual(
            self.recall(estimate, output / "sparse_eval_result.npy"),
            {1.0: 100.0, 5.0: 100.0},
        )

    def test_partial_trajectory_without_control_point_alignment_is_scored(
        self,
    ):
        # Covers too few control points for the sparse alignment, so the CP
        # score is 0, but the pose recall still reflects the covered part.
        estimate = self.scene.write_estimate(
            self.directory / "estimate.txt", indices=range(NUM_FRAMES // 4)
        )
        output = self.directory / "eval_cp"
        with self.assertLogs("lamaria", level="INFO") as logs:
            self.assertTrue(
                evaluate_wrt_control_points.run(
                    estimate,
                    self.scene.write_control_points(self.directory / "cp.json"),
                    self.scene.write_calibration(self.directory / "calib.json"),
                    output,
                )
            )
        self.assertIn("CP Score: 0.0000", "\n".join(logs.output))
        self.assertEqual(
            self.recall(estimate, output / "sparse_eval_result.npy"),
            {1.0: 25.0, 5.0: 25.0},
        )


if __name__ == "__main__":
    unittest.main()
