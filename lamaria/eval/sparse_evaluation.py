import numpy as np
import pyceres
import pycolmap

from .. import logger
from ..structs.control_point import (
    ControlPoints,
    get_cps_for_initial_alignment,
    run_control_point_triangulation,
)
from ..structs.monocular import (
    CAM0_ID,
    cam1_from_cam0_translation,
)
from ..structs.sparse_eval import (
    SparseEvalResult,
    SparseEvalVariables,
    get_problem_for_sparse_alignment,
)


def estimate_initial_alignment_from_control_points(
    control_points: ControlPoints,
) -> pycolmap.Sim3d | None:
    """Estimate a robust Sim3d from control points.

    Args:
        control_points (ControlPoints): Control points dictionary.
    Returns:
        sim3d (pycolmap.Sim3d | None): The estimated Sim3d or None if
            estimation failed.
    """
    triangulated_cp_alignment, topo_cp_alignment = (
        get_cps_for_initial_alignment(control_points)
    )

    if triangulated_cp_alignment is None or topo_cp_alignment is None:
        logger.error("Not enough control points for initial alignment")
        return None

    ret = pycolmap.estimate_sim3d_robust(
        triangulated_cp_alignment, topo_cp_alignment, {"max_error": 5}
    )

    if ret is None:
        return None

    robust_sim3d = ret["tgt_from_src"]

    return robust_sim3d


def evaluate_wrt_control_points(
    reconstruction: pycolmap.Reconstruction,
    control_points: ControlPoints,
) -> SparseEvalResult | None:
    """Align already triangulated control points for a metric rig."""
    initial = estimate_initial_alignment_from_control_points(control_points)
    if initial is None:
        logger.error("Robust Sim3d estimation failed")
        return None
    variables = SparseEvalVariables.create_from_inputs(control_points, initial)
    _solve(reconstruction, variables)
    return SparseEvalResult.from_variables(variables)


def _solve(reconstruction, variables):
    problem, options, summary = get_problem_for_sparse_alignment(
        reconstruction, variables
    )
    if variables.baseline is not None:
        options.max_num_iterations = 600
    pyceres.solve(options, problem, summary)
    logger.info(summary.BriefReport())
    variables.update_sim3d_scale()
    return summary


def evaluate_monocular(
    reconstruction: pycolmap.Reconstruction, control_points: ControlPoints
) -> SparseEvalResult | None:
    """Initialize from cam0, refine scale once, then score stereo CPs."""
    run_control_point_triangulation(
        reconstruction, control_points, cam0_only=True
    )
    cam0_ids = {
        image.name: iid
        for iid, image in reconstruction.images.items()
        if image.camera_id == CAM0_ID
    }
    active = {}
    for tag, cp in control_points.items():
        if cp.is_triangulated():
            ids = [iid for iid, _ in cp.inlier_detections]
        else:
            # Failed triangulation clears the inliers. Check the original
            # observations, but allow a single cam0 view to use stereo.
            ids = [
                cam0_ids[name]
                for name in cp.image_name_to_detection
                if name in cam0_ids
            ]
            if len(ids) < 2:
                active[tag] = cp
                continue

        centers = [reconstruction.images[i].projection_center() for i in ids]
        if len(centers) < 2 or np.allclose(
            centers, centers[0], rtol=0, atol=1e-10
        ):
            logger.warning(f"Rejecting CP {cp.name} with no cam0 motion")
            cp.triangulated = None
            cp.inlier_detections = []
            cp.inlier_ratio = 0.0
            continue
        active[tag] = cp

    initial = estimate_initial_alignment_from_control_points(active)
    if initial is None:
        logger.error("Cannot initialize monocular scale from cam0")
        return None
    mono = SparseEvalVariables.create_from_inputs(active, initial)
    summary = _solve(reconstruction, mono)
    scale = mono.sim3d.scale
    if not summary.IsSolutionUsable() or not np.isfinite(scale) or scale <= 0:
        logger.error("Invalid cam0 alignment")
        return None

    baseline = cam1_from_cam0_translation(reconstruction)
    run_control_point_triangulation(
        reconstruction, active, baseline=baseline, scale=scale
    )
    joint = SparseEvalVariables.create_from_inputs(active, mono.sim3d)
    joint.baseline = baseline
    summary = _solve(reconstruction, joint)
    scale = joint.sim3d.scale
    if (
        summary.termination_type != pyceres.TerminationType.CONVERGENCE
        or not np.isfinite(scale)
        or scale <= 0
    ):
        logger.error("Joint stereo alignment did not converge to a valid scale")
        return None

    # Survey priors affect auxiliary points. Only score image triangulations.
    run_control_point_triangulation(
        reconstruction, active, baseline=baseline, scale=scale
    )
    return SparseEvalResult(
        alignment=joint.sim3d,
        cp_summary={tag: cp.summary() for tag, cp in control_points.items()},
    )
