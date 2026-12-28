from types import SimpleNamespace

import numpy as np
import pyceres
import pycolmap

from lamaria.structs.control_point import ControlPoint
from lamaria.structs.sparse_eval import (
    SparseEvalVariables,
    get_problem_for_sparse_alignment,
)


def test_loss_only_changes_whitened_survey_residuals():
    camera = pycolmap.Camera(
        camera_id=1,
        model="PINHOLE",
        width=640,
        height=480,
        params=[300.0, 300.0, 320.0, 240.0],
    )
    image = SimpleNamespace(camera_id=1, cam_from_world=pycolmap.Rigid3d)
    rec = SimpleNamespace(images={1: image}, cameras={1: camera})
    point = ControlPoint(
        "tag",
        np.array([0.2, 0.0, 3.0]),
        np.eye(3) * 0.02**2,
        triangulated=np.array([0.0, 0.0, 3.0]),
        inlier_detections=[(1, np.array([330.0, 240.0]))],
    )

    def residuals(**kwargs):
        variables = SparseEvalVariables.create_from_inputs(
            {1: point}, pycolmap.Sim3d()
        )
        problem, _, _ = get_problem_for_sparse_alignment(
            rec, variables, **kwargs
        )
        return np.abs(problem.evaluate_residuals())

    l2 = residuals(alignment_loss=pyceres.TrivialLoss())
    np.testing.assert_allclose(l2, [10, 0, 10, 0, 0])
    np.testing.assert_allclose(
        residuals(), residuals(alignment_loss=pyceres.HuberLoss(3))
    )
    for loss in (pyceres.HuberLoss(3), pyceres.CauchyLoss(3)):
        robust = residuals(alignment_loss=loss)
        np.testing.assert_allclose(robust[:2], l2[:2])
        assert 0 < robust[2] < l2[2]
    np.testing.assert_array_equal(point.triangulated, [0, 0, 3])

    # Below the Huber transition, a 2 cm discrepancy at 2 cm sigma
    # must have the same weight as the least-squares residual.
    point.topo[0] = 0.02
    np.testing.assert_allclose(residuals(), [10, 0, 1, 0, 0])
