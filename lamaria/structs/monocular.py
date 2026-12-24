"""Geometry for a cam0 trajectory whose translation units are unknown."""

import numpy as np
import pyceres
import pycolmap
import pycolmap.cost_functions

# initialize_reconstruction_from_calibration_file uses camera 1 for the IMU.
CAM0_ID = 2
CAM1_ID = 3


def cam1_from_cam0_translation(rec: pycolmap.Reconstruction) -> np.ndarray:
    """Metric translation expressed in cam1 coordinates."""
    rig = rec.rigs[1]
    left = rig.sensor_from_rig(rec.cameras[CAM0_ID].sensor_id)
    right = rig.sensor_from_rig(rec.cameras[CAM1_ID].sensor_id)
    return (right * left.inverse()).translation.copy()


def scaled_pose(
    image: pycolmap.Image, baseline: np.ndarray, scale: float
) -> pycolmap.Rigid3d:
    """Replace the metric offset already in the rig by baseline / scale."""
    pose = image.cam_from_world()
    if image.camera_id == CAM1_ID:
        pose = pycolmap.Rigid3d(
            pose.rotation, pose.translation + baseline * (1 / scale - 1)
        )
    return pose


class ScaledBaselineCost(pyceres.CostFunction):
    """Cam1 pixel residual with a shared Sim(3) log-scale parameter."""

    def __init__(self, camera, pixel, pose, baseline):
        super().__init__()
        self.set_num_residuals(2)
        self.set_parameter_block_sizes([3, 1])
        # The native cost handles the actual camera model and distortion.
        # Remove the metric translation once, then add it back in trajectory
        # units by shifting X before applying the fixed world-to-camera pose.
        self.direction = pose.rotation.matrix().T @ baseline
        self.params = camera.params.copy()
        self.cost = pycolmap.cost_functions.ReprojErrorCost(
            camera.model,
            np.eye(2),
            pixel,
            pycolmap.Rigid3d(pose.rotation, pose.translation - baseline),
        )

    def Evaluate(self, parameters, residuals, jacobians):
        point, log_scale = parameters
        with np.errstate(over="ignore"):
            offset = self.direction * np.exp(-log_scale[0])
        if not np.isfinite(offset).all():
            return False
        value, derivatives = self.cost.evaluate(point + offset, self.params)
        residuals[:] = value.ravel()
        if jacobians is not None:
            if jacobians[0] is not None:
                jacobians[0][:] = derivatives[0].ravel()
            if jacobians[1] is not None:
                jacobians[1][:] = derivatives[0] @ -offset
        return True
