"""Synthetic stereo tests for sparse alignment with different losses."""

import unittest

import numpy as np
import pyceres
import pycolmap

from lamaria.eval.sparse_evaluation import (
    estimate_initial_alignment_from_control_points,
)
from lamaria.structs.control_point import (
    ControlPoint,
    run_control_point_triangulation,
)
from lamaria.structs.sparse_eval import (
    SparseEvalResult,
    SparseEvalVariables,
    get_problem_for_sparse_alignment,
)
from lamaria.structs.trajectory import Trajectory
from lamaria.utils.constants import ARIA_CAMERAS
from lamaria.utils.metrics import calculate_control_point_score, calculate_error

# Fractions refer to the ordered reference poses. Stop is exclusive.
JUMPS = {
    "last10": (0.9, 1, 100),
    "last20": (0.8, 1, 100),
    "last50": (0.5, 1, 100),
    "last80": (0.2, 1, 100),
    "recover": (0.5, 0.7, 100),
    "last20_1km": (0.8, 1, 1000),
    "last20_5m": (0.8, 1, 5),
}
TAILS = {"drift10": 0.9, "drift50": 0.5, "drift80": 0.2}


def offsets(case, xyz, angle):
    n = len(xyz)
    t = np.arange(n) / n
    direction = np.array([np.cos(angle), np.sin(angle), 0])
    if case == "bounded":
        # Constant bias would be absorbed by a global translation.
        phase = 4 * np.pi * t + angle
        return 2 * np.column_stack((np.cos(phase), np.sin(phase), np.zeros(n)))
    if case == "gradual":
        return np.linspace(0, 10, n)[:, None] * direction
    if case == "scale":
        # Local step lengths grow from 1x to 1.2x, anchored at the first pose.
        extra = np.diff(xyz, axis=0) * np.linspace(0, 0.2, n - 1)[:, None]
        return np.vstack((np.zeros(3), extra.cumsum(axis=0)))
    delta = np.zeros_like(xyz, dtype=float)
    if case in TAILS:
        start = int(n * TAILS[case])
        delta[start:] = np.linspace(100, 200, n - start)[:, None] * direction
    elif case != "clean":
        start, stop, distance = JUMPS[case]
        delta[int(n * start) : int(n * stop)] = distance * direction
    return delta


def scene(case):
    """Observe 20 surveyed tags around a loop from five stereo poses each."""

    rec = pycolmap.Reconstruction()
    rig = pycolmap.Rig(rig_id=1)
    baseline = np.array([-0.14, 0.0, 0.0])
    # Match the Aria rig with cam0 colocated with the reference IMU.
    for cid in (1, 2, 3):
        camera = pycolmap.Camera(
            camera_id=cid,
            model="PINHOLE",
            width=640,
            height=480,
            params=[300.0, 300.0, 320.0, 240.0],
        )
        rec.add_camera(camera)
        if cid == 1:
            rig.add_ref_sensor(camera.sensor_id)
        else:
            rig.add_sensor(
                camera.sensor_id,
                pycolmap.Rigid3d(
                    pycolmap.Rotation3d(), baseline if cid == 3 else np.zeros(3)
                ),
            )
    rec.add_rig(rig)
    traj = Trajectory(invert_poses=False)
    timestamps = {label: {"sorted_keys": []} for _, label in ARIA_CAMERAS}
    points = {}
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    centers = np.column_stack(
        (50 * np.cos(angles), 50 * np.sin(angles), np.full(20, 5.0))
    )
    for i, (center, shift) in enumerate(
        zip(centers, offsets(case, centers, 0), strict=True)
    ):
        # Rotate 90 degrees about the radial axis to look along the loop.
        theta = angles[i]
        rotation = pycolmap.Rotation3d(
            np.array([np.cos(theta), np.sin(theta), 0, 1]) / np.sqrt(2)
        )
        xyz = center + rotation * np.array([0.0, 0.0, 3.0 + 0.2 * (i % 3)])
        point = ControlPoint(str(i), xyz, np.eye(3) * 0.02**2)
        points[i] = point
        for x in np.linspace(-1, 1, 5):
            pos = center + rotation * np.array([x, 0.0, 0.0])
            stamp = (len(traj._poses) + 1) * 50_000_000
            traj._timestamps.append(stamp)
            # Only the estimated pose drifts. Pixels come from the true pose.
            traj._poses.append(pycolmap.Rigid3d(rotation, pos + shift))
            for cid, (_, label) in enumerate(ARIA_CAMERAS, start=2):
                name = f"{label}-{stamp}"
                timestamps[label][stamp] = name
                timestamps[label]["sorted_keys"].append(stamp)
                ray = rotation.inverse() * (xyz - pos) + (
                    baseline if cid == 3 else 0
                )
                point.image_name_to_detection[name] = rec.cameras[
                    cid
                ].img_from_cam(ray)
    return traj.add_estimate_poses_to_reconstruction(rec, timestamps), points


def fit(case, **kwargs):
    rec, points = scene(case)
    pycolmap.set_random_seed(0)
    run_control_point_triangulation(rec, points)
    initial = estimate_initial_alignment_from_control_points(points)
    assert initial is not None
    variables = SparseEvalVariables.create_from_inputs(points, initial)
    problem, options, summary = get_problem_for_sparse_alignment(
        rec, variables, **kwargs
    )
    options.minimizer_progress_to_stdout = False
    pyceres.solve(options, problem, summary)
    assert summary.IsSolutionUsable()
    variables.update_sim3d_scale()
    return SparseEvalResult.from_variables(variables)


class SparseAlignmentTest(unittest.TestCase):
    def test_clean_loop(self):
        for result in (
            fit("clean"),
            fit("clean", alignment_loss=pyceres.HuberLoss(3)),
        ):
            np.testing.assert_allclose(calculate_error(result), 0, atol=1e-6)
            self.assertAlmostEqual(float(result.alignment.scale), 1)
            self.assertEqual(calculate_control_point_score(result), 100)

    def test_jump_preserves_good_points_without_excluding_bad_ones(self):
        default = fit("last10")
        explicit = fit("last10", alignment_loss=pyceres.TrivialLoss())
        np.testing.assert_allclose(
            calculate_error(default), calculate_error(explicit)
        )
        robust = fit("last10", alignment_loss=pyceres.HuberLoss(3))
        errors = calculate_error(robust)
        self.assertEqual(len(errors), 20)
        self.assertTrue(np.all(errors[:18] < 0.2))
        self.assertTrue(np.all(errors[18:] > 90))
        self.assertAlmostEqual(float(robust.alignment.scale), 1, delta=0.01)
        self.assertGreater(
            calculate_control_point_score(robust),
            calculate_control_point_score(default),
        )
        self.assertTrue(80 < calculate_control_point_score(robust) <= 90)

    def test_recovery_and_bounded_error(self):
        def score(case):
            result = fit(case, alignment_loss=pyceres.HuberLoss(3))
            return calculate_control_point_score(result)

        # A 100 m jump at halfway lasts either 4 or 10 of the 20 tags.
        recovered = score("recover")
        permanent = score("last50")
        bounded = score("bounded")
        self.assertTrue(70 < recovered <= 80)
        self.assertTrue(35 < bounded < 50)
        self.assertLess(permanent, bounded)


def test_jump_and_recovery_share_onset():
    xyz = np.zeros((100, 3))
    permanent = offsets("last50", xyz, 0)
    recovered = offsets("recover", xyz, 0)
    np.testing.assert_array_equal(permanent[:50], 0)
    np.testing.assert_array_equal(permanent[50:, 0], 100)
    np.testing.assert_array_equal(recovered[:70], permanent[:70])
    np.testing.assert_array_equal(recovered[70:], 0)
    np.testing.assert_array_equal(xyz, 0)


def test_bounded_error_is_not_a_constant_translation():
    error = offsets("bounded", np.zeros((100, 3)), np.pi / 2)
    np.testing.assert_allclose(np.linalg.norm(error, axis=1), 2)
    np.testing.assert_allclose(error.mean(axis=0), 0, atol=1e-12)


def test_scale_drift_changes_steps_and_preserves_origin():
    xyz = np.arange(60).reshape(20, 3)
    estimate = xyz + offsets("scale", xyz, 0)
    np.testing.assert_array_equal(estimate[0], xyz[0])
    ratio = np.diff(estimate, axis=0) / np.diff(xyz, axis=0)
    np.testing.assert_allclose(ratio[:, 0], np.linspace(1, 1.2, 19))


def test_drifting_tail_keeps_growing_after_jump():
    delta = offsets("drift80", np.zeros((100, 3)), np.pi / 2)
    np.testing.assert_array_equal(delta[:20], 0)
    np.testing.assert_allclose(delta[20:, 1], np.linspace(100, 200, 80))
