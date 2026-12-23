import argparse
import sys
from pathlib import Path

from lamaria import logger
from lamaria.eval.sparse_evaluation import (
    evaluate_monocular,
    evaluate_wrt_control_points,
)
from lamaria.structs.control_point import (
    load_cp_json,
    run_control_point_triangulation,
)
from lamaria.structs.trajectory import (
    DEFAULT_MODALITY,
    INPUT_MODALITIES,
    Trajectory,
)
from lamaria.utils.aria import initialize_reconstruction_from_calibration_file
from lamaria.utils.metrics import (
    calculate_control_point_recall,
    calculate_control_point_score,
)


def run(
    estimate: Path,
    cp_json_file: Path,
    device_calibration_json: Path,
    output_path: Path,
    input_modality: str = DEFAULT_MODALITY,
) -> bool:
    """Run sparse evaluation for sequences that observe control points.

    Args:
        estimate (Path): Path to the pose estimate file.
        cp_json_file (Path): Path to the sparse ground-truth JSON file
            containing control point data.
        device_calibration_json (Path): Path to the device calibration JSON.
        output_path (Path): Directory where intermediate data and
        evaluation results will be saved.
        input_modality: Sensor inputs used by the method. Visual-only
            methods submit world_from_cam0, inertial methods world_from_imu.

    Returns:
        bool: True if the evaluation was successful, False otherwise.

    Notes:
        Expected estimate file format (space-separated columns):
        ```
        timestamp tx ty tz qx qy qz qw
        ```
    """
    if input_modality not in INPUT_MODALITIES:
        logger.error(f"Unknown input modality: {input_modality}")
        return False
    traj = Trajectory.load_from_file(
        estimate,
        invert_poses=False,
        input_modality=input_modality,
    )
    if not traj.is_loaded():
        logger.error("Estimate could not be loaded")
        return False

    init_reconstruction = initialize_reconstruction_from_calibration_file(
        device_calibration_json
    )
    control_points, timestamp_to_images = load_cp_json(cp_json_file)

    reconstruction = traj.add_estimate_poses_to_reconstruction(
        init_reconstruction, timestamp_to_images
    )

    if input_modality == "monocular":
        result = evaluate_monocular(reconstruction, control_points)
    else:
        run_control_point_triangulation(reconstruction, control_points)
        result = evaluate_wrt_control_points(reconstruction, control_points)

    if result is None:
        logger.error("Sparse evaluation failed.")
        return False

    result_path = output_path / "sparse_eval_result.npy"
    result.save_as_npy(result_path)

    score = calculate_control_point_score(result)
    recall = calculate_control_point_recall(result)

    logger.info(f"CP Score: {score:.4f}")
    logger.info(f"CP Recall @ 1m: {recall:.4f}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run baseline sparse evaluation"
    )
    parser.add_argument(
        "--estimate",
        type=Path,
        required=True,
        help="Path to the pose estimate file produced by a specific method",
    )
    parser.add_argument(
        "--cp_json_file",
        type=Path,
        required=True,
        help="Path to the sparse GT JSON file",
    )
    parser.add_argument(
        "--device_calibration_json",
        type=Path,
        required=True,
        help="Path to the Aria device calibration JSON file, "
        "found on the Lamaria website",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        required=True,
        help="Path to the output folder where intermediate data "
        "and evaluation results will be saved",
    )
    parser.add_argument(
        "--input_modality",
        choices=INPUT_MODALITIES,
        default=DEFAULT_MODALITY,
        help="Visual-only methods submit world_from_cam0 poses. Inertial "
        "methods submit world_from_imu poses (default: %(default)s).",
    )
    args = parser.parse_args()

    success = run(
        args.estimate,
        args.cp_json_file,
        args.device_calibration_json,
        args.output_path,
        args.input_modality,
    )
    sys.exit(0 if success else 1)
