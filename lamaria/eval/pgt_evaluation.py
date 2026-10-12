import numpy as np
import pycolmap
from evo.core.geometry import GeometryException

from .. import logger
from ..structs.trajectory import Trajectory, associate_trajectories
from .evo_evaluation import convert_trajectory_to_evo_posetrajectory


def estimate_alignment_wrt_pgt(
    est_traj: Trajectory,
    gt_traj: Trajectory,
) -> pycolmap.Sim3d | None:
    """Align the estimate to the pGT trajectory with Umeyama via evo, the
    same alignment ``evaluate_wrt_mps`` uses.

    Fallback for estimates whose control point alignment could not be
    estimated, e.g. because they cover too few control points.
    Important:
        The trajectories must be associated (same timestamps).
    Args:
        est_traj (Trajectory): Estimated trajectory.
        gt_traj (Trajectory): Pseudo ground-truth trajectory.
    Returns:
        pgt_from_est (pycolmap.Sim3d | None): The alignment, or None if it
            could not be estimated (e.g. fewer than three poses).
    """
    est_pose_traj = convert_trajectory_to_evo_posetrajectory(est_traj)
    gt_pose_traj = convert_trajectory_to_evo_posetrajectory(gt_traj)
    try:
        r, t, s = est_pose_traj.align(gt_pose_traj, correct_scale=True)
    except GeometryException as e:
        logger.error(f"pGT alignment failed: {e}")
        return None

    return pycolmap.Sim3d(s, pycolmap.Rotation3d(r), t)


def evaluate_wrt_pgt(
    est_traj: Trajectory,
    gt_traj: Trajectory,
    sim3d: pycolmap.Sim3d | None,
) -> None | np.ndarray:
    """
    Evaluate an estimated trajectory with respect to a pseudo
    ground-truth trajectory that observes control points.
    Important:
        This function assumes that invert_poses=False for both trajectories.
    Args:
        est_traj (Trajectory): Estimated trajectory.
        gt_traj (Trajectory): Pseudo ground-truth trajectory.
        sim3d (pycolmap.Sim3d | None): Similarity transformation from the
            estimated trajectory to the control points obtained from
            sparse evaluation. None if it could not be estimated; the
            estimate is then aligned to the pGT trajectory itself.
    Returns:
        error (np.ndarray | None): 2D position error of every estimated
            pose that matches a pGT pose, or None if the evaluation failed.
    """

    est_traj, gt_traj = associate_trajectories(est_traj, gt_traj)
    if est_traj is None or gt_traj is None:
        logger.error("Trajectory association failed.")
        return None

    if sim3d is None:
        logger.info("Aligning the estimate to the pGT trajectory")
        sim3d = estimate_alignment_wrt_pgt(est_traj, gt_traj)
        if sim3d is None:
            return None

    est_traj.transform(sim3d)
    E = est_traj.positions - gt_traj.positions
    error = np.array([np.linalg.norm(e[:2]) for e in E])

    logger.info("pGT evaluation completed successfully!")
    return error
