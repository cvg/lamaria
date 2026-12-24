"""Test monocular evaluation with fixed survey points and image detections."""

import os
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyceres
import pycolmap
from scipy.spatial.transform import Rotation

import evaluate_wrt_control_points as cli
from lamaria.eval import sparse_evaluation as evaluation
from lamaria.structs.control_point import ControlPoint
from lamaria.structs.monocular import ScaledBaselineCost, scaled_pose
from lamaria.structs.trajectory import Trajectory
from lamaria.utils.constants import ARIA_CAMERAS
from lamaria.utils.metrics import calculate_control_point_score, calculate_error

# Per-axis Gaussian sigmas (metres, radians) and expected CP score range.
# Small errors can still score 100 because of the 5 cm scoring plateau.
POSE_NOISE = (
    (0.0, 0.0, (100, 100)),
    (0.05, 0.0, (95, 100)),
    (0.0, 0.01, (95, 100)),
    (0.01, 0.001, (95, 100)),
    (0.05, 0.005, (95, 100)),
    (0.10, 0.010, (80, 99.5)),
)

BASELINE = np.array([-0.14, 0.01, 0.0])
POINTS = np.array(
    [
        [-0.4, -0.3, 3.0],
        [0.5, -0.6, 3.1],
        [0.1, 0.5, 2.8],
        [-0.7, 0.6, 3.3],
        [0.6, 0.4, 3.6],
    ]
)


def synthetic_scene(factor=1.0, baseline=BASELINE, input_modality="monocular"):
    rec = pycolmap.Reconstruction()
    rig = pycolmap.Rig(rig_id=1)
    for i in (1, 2, 3):
        camera = pycolmap.Camera(
            camera_id=i,
            model="PINHOLE",
            width=640,
            height=480,
            params=[300.0, 300.0, 320.0, 240.0],
        )
        rec.add_camera(camera)
        if i == 1:
            rig.add_ref_sensor(camera.sensor_id)
        else:
            rig.add_sensor(
                camera.sensor_id,
                pycolmap.Rigid3d(
                    pycolmap.Rotation3d(),
                    np.array([0.03, 0, 0]) + (baseline if i == 3 else 0),
                ),
            )
    rec.add_rig(rig)
    traj = Trajectory(invert_poses=False, input_modality=input_modality)
    ts = {label: {"sorted_keys": []} for _, label in ARIA_CAMERAS}
    points = {
        i: ControlPoint(str(i), xyz.copy(), np.eye(3) * 0.0004)
        for i, xyz in enumerate(POINTS)
    }
    for j, x in enumerate(np.linspace(-1, 1, 25)):
        stamp = (j + 1) * 50_000_000
        center = np.array([x, 0.0, 0.0])
        traj._timestamps.append(stamp)
        traj._poses.append(
            pycolmap.Rigid3d(pycolmap.Rotation3d(), factor * center)
        )
        i = j % len(points)
        for cid, (_, label) in enumerate(ARIA_CAMERAS, start=2):
            name = f"{label}-{j}"
            ts[label][stamp] = name
            ts[label]["sorted_keys"].append(stamp)
            # Only stereo can recover the last point.
            if cid == 2 and i == 4 and j != 4:
                continue
            xyz = POINTS[i] - center + (baseline if cid == 3 else 0)
            points[i].image_name_to_detection[name] = rec.cameras[
                cid
            ].img_from_cam(xyz)
    return rec, points, traj, ts


def scene(factor, baseline=BASELINE, input_modality="monocular"):
    rec, points, traj, ts = synthetic_scene(factor, baseline, input_modality)
    return traj.add_estimate_poses_to_reconstruction(rec, ts), points


class MonocularTest(unittest.TestCase):
    def check_sim3_score(self, rec, points, gt, ts, *, levels, tolerance):
        transform = pycolmap.Sim3d(
            7.0,
            pycolmap.Rotation3d(np.array([0.2, -0.4, 0.4, 0.8])),
            np.array([3.0, -5.0, 2.0]),
        )

        def evaluate(traj):
            reconstruction = traj.add_estimate_poses_to_reconstruction(
                pycolmap.Reconstruction(rec), ts
            )
            pycolmap.set_random_seed(0)
            result = evaluation.evaluate_monocular(
                reconstruction, deepcopy(points)
            )
            self.assertIsNotNone(result)
            return calculate_control_point_score(result), result.alignment.scale

        # Reuse the same perturbation directions at every noise level.
        noise = np.random.default_rng(42).standard_normal((len(gt), 6))
        for sigma_m, sigma_rad, (low, high) in levels:
            with self.subTest(sigma_m=sigma_m, sigma_rad=sigma_rad):
                trajectory = deepcopy(gt)
                for pose, sample in zip(trajectory.poses, noise, strict=True):
                    pose.translation += sigma_m * sample[:3]
                    rotation = Rotation.from_rotvec(sigma_rad * sample[3:])
                    pose.rotation = pose.rotation * pycolmap.Rotation3d(
                        rotation.as_quat()
                    )

                # Apply the Sim(3) after perturbing in metric coordinates.
                score, scale = evaluate(trajectory)
                trajectory.transform(transform)
                new_score, new_scale = evaluate(trajectory)
                self.assertAlmostEqual(
                    new_scale * transform.scale, scale, delta=1e-4
                )
                self.assertAlmostEqual(new_score, score, delta=tolerance)

                for value in (score, new_score):
                    self.assertGreaterEqual(value, low)
                    self.assertLessEqual(value, high)

    def test_sim3_score_with_pose_noise(self):
        self.check_sim3_score(
            *synthetic_scene(), levels=POSE_NOISE, tolerance=0.5
        )

    def test_demo_sim3_score_with_pose_noise(self):
        # Use the public quickstart data when available.
        root = Path(os.environ.get("LAMARIA_DEMO_DIR", "demo"))
        seq = root / "sequence_1_19"
        if not seq.exists():
            self.skipTest("Run quickstart.sh to download sequence_1_19")
        rec = cli.initialize_reconstruction_from_calibration_file(
            seq / "aria_calibrations/sequence_1_19.json"
        )
        points, ts = cli.load_cp_json(
            seq / "ground_truth/control_points/sequence_1_19.json"
        )
        gt = Trajectory.load_from_file(
            seq / "ground_truth/pGT/sequence_1_19.txt",
            invert_poses=False,
            input_modality="monocular",
        )
        # The demo has enough observations to test larger pose errors.
        levels = (
            *POSE_NOISE,
            (0.20, 0.020, (80, 95)),
            (0.50, 0.050, (50, 80)),
        )
        self.check_sim3_score(
            rec, points, gt, ts, levels=levels, tolerance=0.05
        )

    def test_single_pass_scale_invariance(self):
        for factor in (0.01, 1.0, 100.0):
            with self.subTest(factor=factor):
                rec, points = scene(factor)
                pycolmap.set_random_seed(0)
                with patch.object(
                    evaluation, "_solve", wraps=evaluation._solve
                ) as solve:
                    result = evaluation.evaluate_monocular(rec, points)
                self.assertIsNotNone(result)
                solve.assert_called_once()
                self.assertAlmostEqual(
                    result.alignment.scale * factor, 1.0, places=5
                )
                self.assertTrue(np.all(calculate_error(result) < 1e-5))
                self.assertTrue(
                    any(
                        rec.images[i].camera_id == 3
                        for i, _ in points[4].inlier_detections
                    )
                )

    def test_stereo_initialization_uses_robust_scale_with_outlier(self):
        rec, points = scene(2.0)
        points[0].topo[0] += 20.0
        pycolmap.set_random_seed(0)
        with patch.object(
            evaluation,
            "run_control_point_triangulation",
            wraps=evaluation.run_control_point_triangulation,
        ) as triangulate:
            evaluation.evaluate_monocular(rec, points)

        # Check the first stereo pass before joint refinement can move scale.
        stereo = triangulate.call_args_list[1]
        self.assertAlmostEqual(stereo.kwargs["scale"], 0.5, places=5)

    def test_joint_solution_usability(self):
        for termination, accepted in (
            (pyceres.TerminationType.NO_CONVERGENCE, True),
            (pyceres.TerminationType.FAILURE, False),
        ):
            with self.subTest(termination=termination):
                rec, points = scene(1.0)
                summary = pyceres.SolverSummary()
                summary.termination_type = termination
                with patch.object(evaluation, "_solve", return_value=summary):
                    result = evaluation.evaluate_monocular(rec, points)
                self.assertEqual(result is not None, accepted)

    def test_metric_rig_unchanged(self):
        rec, points = scene(1.0)
        evaluation.run_control_point_triangulation(rec, points)
        result = evaluation.evaluate_wrt_control_points(rec, points)
        self.assertAlmostEqual(result.alignment.scale, 1.0, places=5)
        self.assertTrue(np.all(calculate_error(result) < 1e-5))

    def test_failed_cam0_triangulation_at_frozen_pose_is_a_miss(self):
        rec, points = scene(1.0)
        detections = points[0].image_name_to_detection
        # Repeat the first stereo pair at every observation of point 0.
        for j in range(len(points), 25, len(points)):
            rec.frames[j + 1].rig_from_world = rec.frames[1].rig_from_world
            for _, label in ARIA_CAMERAS:
                detections[f"{label}-{j}"] = detections[f"{label}-0"]

        evaluation.run_control_point_triangulation(rec, points, cam0_only=True)
        self.assertFalse(points[0].is_triangulated())
        evaluation.run_control_point_triangulation(rec, points)
        self.assertTrue(points[0].is_triangulated())

        result = evaluation.evaluate_monocular(rec, points)
        self.assertIsNone(result.cp_summary[0].triangulated)
        self.assertEqual(len(result.cp_summary), len(POINTS))
        self.assertTrue(result.cp_summary[4].is_triangulated())

    def test_zero_motion_is_a_miss(self):
        rec, points = scene(1.0)
        triangulate = evaluation.run_control_point_triangulation

        def repeated_pose(rec, cps, **options):
            triangulate(rec, cps, **options)
            if options.get("cam0_only"):
                # Simulate RANSAC accepting redundant rays at one center.
                cps[0].inlier_detections = [cps[0].inlier_detections[0]] * 3

        with patch.object(
            evaluation,
            "run_control_point_triangulation",
            side_effect=repeated_pose,
        ):
            result = evaluation.evaluate_monocular(rec, points)
        self.assertIsNone(result.cp_summary[0].triangulated)
        self.assertEqual(len(result.cp_summary), len(POINTS))

    def test_log_scale_jacobian(self):
        rec, _ = scene(1.0)
        camera = rec.cameras[3]
        pose = pycolmap.Rigid3d(
            pycolmap.Rotation3d(np.array([0.0, 0.6, 0.0, 0.8])), BASELINE
        )
        cost = ScaledBaselineCost(camera, np.zeros((2, 1)), pose, BASELINE)
        point = pose.rotation.inverse() * POINTS[1]

        def evaluate(log_scale):
            residual = np.zeros(2)
            jac = [np.zeros(6), np.zeros(2)]
            self.assertTrue(
                cost.Evaluate([point, np.array([log_scale])], residual, jac)
            )
            return residual, jac[1]

        s = np.log(3)
        value, derivative = evaluate(s)
        np.testing.assert_allclose(
            value, camera.img_from_cam(POINTS[1] + BASELINE / 3)
        )
        h = 1e-6
        numeric = (evaluate(s + h)[0] - evaluate(s - h)[0]) / (2 * h)
        np.testing.assert_allclose(derivative, numeric, atol=1e-6)

    def test_cam0_only_observations_can_be_scored(self):
        rec, points = scene(1.0)
        for cp in points.values():
            cp.image_name_to_detection = {
                n: q
                for n, q in cp.image_name_to_detection.items()
                if n.startswith(ARIA_CAMERAS[0][1])
            }
        result = evaluation.evaluate_monocular(rec, points)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result.alignment.scale, 1.0, places=5)
        self.assertTrue(np.all(calculate_error(result)[:4] < 1e-5))
        self.assertIsNone(result.cp_summary[4].triangulated)

    def test_negative_auxiliary_depth_still_scores_retriangulated_point(self):
        # A forward baseline makes cam1 depth depend on scale. At scale
        # one the point is 11 cm ahead of cam0 and just 1 cm ahead of cam1.
        baseline = np.array([-0.01, 0.0, -0.10])
        rec, points = scene(1.0, baseline)
        near = ControlPoint("near", np.array([0.01, 0.0, 0.11]), np.eye(3))
        points[5] = near
        left, right = ARIA_CAMERAS[0][1], ARIA_CAMERAS[1][1]
        images = {im.name: im for im in rec.images.values()}
        cam1 = images[f"{right}-12"]
        for image in (images[f"{left}-12"], images[f"{left}-13"], cam1):
            camera = rec.cameras[image.camera_id]
            near.image_name_to_detection[image.name] = camera.img_from_cam(
                image.cam_from_world() * near.topo
            )

        # Point 4 enters only at stereo refinement. An inconsistent survey
        # position pulls the scale down while the two cam0 views pin depth.
        points[4].topo[:] = [0.0, 0.0, 3.0]
        pycolmap.set_random_seed(0)
        with patch.object(
            evaluation, "_solve", wraps=evaluation._solve
        ) as solve:
            result = evaluation.evaluate_monocular(rec, points)

        self.assertIsNotNone(result)
        # The cam0 observations have unit scale in this scene.
        initial_scale = 1.0
        final_scale = result.alignment.scale
        auxiliary = solve.call_args.args[1].auxiliary[5]
        self.assertLess(final_scale, initial_scale)

        # The optimized point crosses cam1's image plane as scale changes.
        before = scaled_pose(cam1, baseline, initial_scale)
        after = scaled_pose(cam1, baseline, final_scale)
        self.assertGreater((before * auxiliary)[2], 0)
        self.assertLess((after * auxiliary)[2], 0)

        # Scoring uses the final image triangulation instead.
        scored = result.cp_summary[5].triangulated
        self.assertIn(cam1.image_id, [i for i, _ in near.inlier_detections])
        np.testing.assert_allclose(scored, near.triangulated)
        self.assertGreater((after * scored)[2], 0)

    def test_modality_selects_frame_and_evaluator(self):
        for modality, sensor in (
            ("monocular", "cam0"),
            ("binocular", "cam0"),
            ("monocular_inertial", "imu"),
            ("binocular_inertial", "imu"),
        ):
            with (
                self.subTest(modality=modality),
                patch.object(Trajectory, "load_from_file") as load,
                patch.object(
                    cli, "initialize_reconstruction_from_calibration_file"
                ),
                patch.object(cli, "load_cp_json", return_value=({}, {})),
                patch.object(
                    cli, "run_control_point_triangulation"
                ) as triangulate,
                patch.object(
                    cli, "evaluate_monocular", return_value=None
                ) as mono,
                patch.object(
                    cli, "evaluate_wrt_control_points", return_value=None
                ) as metric,
            ):
                rec, _ = scene(1.0, input_modality=modality)
                # The fixture offsets cam0 by 3 cm from the IMU.
                expected_x = -1.03 if sensor == "imu" else -1.0
                self.assertAlmostEqual(
                    rec.images[1].projection_center()[0], expected_x
                )
                cli.run(None, None, None, None, input_modality=modality)
                load.assert_called_once_with(
                    None, invert_poses=False, input_modality=modality
                )
                self.assertEqual(mono.called, modality == "monocular")
                self.assertEqual(metric.called, modality != "monocular")
                self.assertEqual(triangulate.called, metric.called)

    def test_default_modality_uses_imu(self):
        traj = Trajectory()
        self.assertEqual(traj.input_modality, "binocular_inertial")
        self.assertTrue(traj.uses_imu)

    def test_unknown_modality_is_rejected(self):
        for sensor in ("imu", "cam0"):
            with self.assertRaises(ValueError):
                Trajectory(input_modality=sensor)
        self.assertFalse(cli.run(None, None, None, None, input_modality="imu"))
