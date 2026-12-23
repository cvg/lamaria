<p align="center">
  <h1 align="center"><ins>The LaMAria Dataset</ins> <br>Benchmarking Egocentric Visual-Inertial SLAM at City Scale</h1>
  <h4 align="center">
    <a href="https://github.com/nushakrishnan" target="_blank" rel="noopener noreferrer">Anusha&nbsp;Krishnan</a><sup>*</sup>, 
    <a href="https://github.com/B1ueber2y" target="_blank" rel="noopener noreferrer">Shaohui&nbsp;Liu</a><sup>*</sup>,
    <a href="https://github.com/sarlinpe" target="_blank" rel="noopener noreferrer">Paul-Edouard&nbsp;Sarlin</a><sup>*</sup>,
    Oscar&nbsp;Gentilhomme,<br>
    David&nbsp;Caruso,
    Maurizio&nbsp;Monge,
    Richard&nbsp;Newcombe,
    Jakob&nbsp;Engel,
    Marc&nbsp;Pollefeys
  </h4>
  <p align="center">
  <sup>*</sup>Equal contribution
  </p>
  <p align="center">
    <img src="assets/iccv_logo.png" width="160"/><br/>
  </p>
</p>
<h3 align="center">
  <a href="https://lamaria.ethz.ch" target="_blank" rel="noopener noreferrer">Website</a> |
  <a href="http://arxiv.org/pdf/2509.26639" target="_blank">Paper</a>
</h3>


We present **LaMAria**, an egocentric, city-scale benchmark for **visual-inertial SLAM**, featuring 
~ **22 hours / 70 km** of trajectories with survey-grade control points providing **centimeter-accurate ground truth**.

Using **LaMAria**, you can:
- Evaluate SLAM systems under real-world egocentric setup: low light, moving platforms, exposure changes, time-varying sensor calibrations.
- Benchmark against highly accurate ground truths.

This dataset offers 23 training sequences and 63 test sequences. 

<p align="center">
  <img src="assets/teaser_final.png" alt="Overview of LaMAria" width="900"/><br/>
  <em>Figure 1: Overview of the LaMAria dataset and benchmark.</em>
</p>

To learn more about the dataset, please refer to our main dataset website or our paper.

## Table of Contents
- [Installation](#installation)
- [Downloading the Dataset](#downloading-the-dataset)
- [Evaluation](#evaluation)
  - [Evaluation w.r.t. Control Points](#evaluation-wrt-control-points)
  - [Evaluation w.r.t. Pseudo-GT](#evaluation-wrt-pseudo-gt)
  - [EVO Evaluation w.r.t. MPS](#evo-evaluation-wrt-mps)
- [Converting VRS to ASL/ROSbag format](#converting-vrs-to-aslrosbag-format)
- [Example Visual-Inertial Optimization](#example-visual-inertial-optimization)
- [BibTeX Citation](#bibtex-citation)
- [License](#license)


## Installation

Create an environment:
```bash
python3 -m venv lamaria_env
source lamaria_env/bin/activate
```

Install the package:
```bash
git clone git@github.com:cvg/lamaria.git
cd lamaria
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Downloading the dataset
Our dataset is fully hosted via the archive <a href="https://cvg-data.inf.ethz.ch/lamaria/" target="_blank" rel="noopener noreferrer">here</a>.

```bash
python -m tools.download_lamaria --help
```

We provide a downloading script [here](tools/download_lamaria.py), which can be used to download:
- Specific sequences or entire sets (training/test).
- Specific types:
  - Raw - Downloads raw `.vrs` files and Aria calibration file.
  - ASL - Downloads ASL folder and pinhole calibration file.
  - ROSbag - Downloads ROS1 bag and pinhole calibration file.
  - All - Downloads both raw and pinhole data.

Ground truth files are automatically downloaded for the training sequences. 

### Data sizes
- Raw data (vrs + aria_calibrations): ~890G (training: ~117G + test: ~773G)
- ASL folder + pinhole_calibrations: ~1.1T (training: ~170G + test: ~884G)
- ROSbag + pinhole_calibrations: ~1.5T (training: ~247G + test: ~1.3T)

### Some example commands

To download the raw data of a specific sequence (e.g., `R_01_easy`):
```bash
python -m tools.download_lamaria --output_dir ./lamaria_data \
       --sequences R_01_easy --type raw
```
To download 3 custom sequences in rosbag format:
```bash
python -m tools.download_lamaria --output_dir ./lamaria_data \
       --sequences R_01_easy R_02_easy R_03_easy --type rosbag
```
To download 3 custom sequences in asl format:
```bash
python -m tools.download_lamaria --output_dir ./lamaria_data \
       --sequences R_01_easy R_02_easy R_03_easy --type asl
```
To download all training sequences in both raw and pinhole formats:
```bash
python -m tools.download_lamaria --output_dir ./lamaria_data \
       --set training --type all
```

The downloaded raw data is stored in the following way:
```
output_dir/
├── training/
│   ├── R_01_easy/
│   │   ├── aria_calibrations/
│   │   │   └── R_01_easy.json
│   │   ├── ground_truth/
│   │   │   ├── pGT/
│   │   │   │   └── R_01_easy.txt
│   │   │   └── control_points/
│   │   │       └── # if sequence has CPs
│   │   ├── raw_data/
│   │   │   └── R_01_easy.vrs
│   └── ...
└── test/ # no ground truth
    └── sequence_1_1
```

For more information about the training and test sequences, refer to the <a href="https://lamaria.ethz.ch/slam_datasets" target="_blank" rel="noopener noreferrer">dataset details</a>. To learn more about the various data formats, calibration files and ground-truths, visit our <a href="https://lamaria.ethz.ch/slam_documentation" target="_blank" rel="noopener noreferrer">documentation</a>.

## Evaluation
Our training and test sequences are categorized into varying challenges. To evaluate your SLAM results on our data, we provide two main ways:
1. **Evaluation via the website**: Upload your results on our <a href="https://lamaria.ethz.ch/login" target="_blank" rel="noopener noreferrer">website</a> to get evaluation results. **All sequences can be submitted via our website.** Results on test sequences are displayed on the public [leaderboard](https://www.lamaria.ethz.ch/leaderboard).
2. **Standalone evaluation**: Run the evaluation scripts locally using the provided `lamaria` package. These scripts can be run only on the training sequences (since ground truth is required).

### Input format
The input pose estimate file must be a text file where each line corresponds to a timestamped pose in the following format:
```
timestamp tx ty tz qx qy qz qw
```
The timestamp must be in nanoseconds.

### Download demo data
We provide a small script `quickstart.sh` that downloads demo data from the archive. The standalone evaluations and example visual-inertial optimization can be run on the downloaded data.

```bash
chmod +x quickstart.sh
./quickstart.sh
```

The first sequence of the controlled experimental set (R_01_easy) and additional set (sequence_1_19) are stored in the `demo/` folder.

### Evaluation w.r.t. Control Points
Three sequences in the controlled experimental set and the additional set sequences can be evaluated w.r.t. control points. This script computes the score and control point recall based on the alignment of the estimated trajectory to the control points.

To perform the evaluation on the downloaded demo data:
```bash
python -m evaluate_wrt_control_points --estimate demo/estimate/sequence_1_19.txt \
       --cp_json_file demo/sequence_1_19/ground_truth/control_points/sequence_1_19.json \
       --device_calibration_json demo/sequence_1_19/aria_calibrations/sequence_1_19.json \
       --input_modality binocular_inertial \
       --output_path demo_outputs/eval_cp
```

The command saves the alignment and control point results in
`demo_outputs/eval_cp`. Choose `--input_modality` according to the sensors
used by the method. The evaluator derives the pose frame from this choice.

| Input modality | Expected poses | Translation units |
| --- | --- | --- |
| `monocular` | `world_from_cam0` | Arbitrary |
| `binocular` | `world_from_cam0` | Metres |
| `monocular_inertial` | `world_from_imu` | Metres |
| `binocular_inertial` (default) | `world_from_imu` | Metres |

#### Monocular trajectories with unknown scale

Only `--input_modality monocular` enables joint scale refinement.
The evaluator initializes scale from cam0 observations, then triangulates
with both cameras. A single stereo refinement shares the Sim(3) scale
between survey alignment and cam1 reprojection, keeping the physical
baseline fixed. It retriangulates once at the final scale for scoring.
The saved alignment maps the original input trajectory to survey coordinates.

Repeated cam0 observations from a single camera center count as a miss,
even when cam0 triangulation fails. A single cam0 observation remains
eligible for stereo triangulation. Evaluation can proceed without cam1
inliers. Only the final image triangulations contribute to the score.
An auxiliary point behind a camera during refinement does not disqualify
the trajectory.

Evaluation fails if cam0 initialization fails, the joint solve does not
converge, or either estimated scale is nonfinite or nonpositive. Check the
exit status before using the saved alignment.

To learn more about the control points and sparse evaluation, refer to Section 4.1 and 4.2 of our paper.

### Evaluation w.r.t Pseudo-GT
This script evaluates the estimated trajectory w.r.t. the pseudo-dense ground truth from our ground-truthing pipeline. It requires the alignment obtained from the sparse evaluation (w.r.t. control points). The script computes the pose recall @ 1m and @ 5m, after aligning the estimated trajectory to the pseudo-ground truth.

Pose recall uses all input pseudo-GT keyframes as the denominator; missing estimates count as unrecalled.

To perform the evaluation on the downloaded demo data:
```bash
python -m evaluate_wrt_pgt --estimate demo/estimate/sequence_1_19.txt \
       --gt_estimate demo/sequence_1_19/ground_truth/pGT/sequence_1_19.txt \
       --sparse_eval_result demo_outputs/eval_cp/sparse_eval_result.npy
```

### EVO Evaluation w.r.t MPS
This script evaluates the estimated trajectory w.r.t. the pseudo-dense ground truth from Machine Perception Services (MPS). It computes the Absolute Trajectory Error (ATE) RMSE between the two trajectories.

To perform the evaluation on the downloaded demo data:
```bash
python -m evaluate_wrt_mps --estimate demo/estimate/R_01_easy.txt \
       --gt_estimate demo/R_01_easy/ground_truth/pGT/R_01_easy.txt
```

This method is used to evaluate results on the controlled experimental set, where the gt estimate file is built directly from the MPS estimated trajectory.

## Converting VRS to ASL/ROSbag format

We provide some utility scripts in the `tools/` folder to convert between different data formats used in our dataset.

<details>
<summary>Click to expand commands</summary>
<br>

1. Converting from `.vrs` to ASL folder format:
```bash
python -m tools.vrs_to_asl_folder --vrs_file path/to/sequence.vrs --output_asl_folder path/to/output_asl_folder
``` 

2. Converting from ASL folder to ROS1 bag:
```bash
python -m tools.asl_folder_to_rosbag --input_asl_folder path/to/asl_folder --output_rosbag path/to/output.bag
```

3. Undistorting ASL folder images to PINHOLE format:
```bash
python -m tools.undistort_asl_folder --calibration_file path/to/calibration.json --asl_folder path/to/asl_folder --output_asl_folder path/to/output_undistorted_asl_folder
```
*Note: The undistortion script requires COLMAP to be installed from source. Please follow the instructions [here](https://colmap.github.io/install.html) to install the library.*

<!-- 4. Rotating ASL folder upright:
```bash
python -m tools.rotate_asl_folder --asl_folder path/to/asl_folder --output_asl_folder path/to/output_upright_asl_folder
``` -->
</details>

## Example Visual-Inertial Optimization

As a byproduct of our groundtruthing pipeline, we provide an example visual-inertial optimization pipeline built within the `lamaria` package. This pipeline takes as input a pose estimate file (in the format described below) and `.vrs`, performs keyframing and triangulation, and optimizes the trajectory using visual and inertial residuals.

The input pose estimate file must follow the same format as described in the [input format](#input-format) section above.

### Additional Installation
To extract images from a `.vrs` file, it is required to install the [VRS Command Line Tools](https://facebookresearch.github.io/vrs/docs/VrsCliTool/). Please follow the instructions [here](https://github.com/facebookresearch/vrs?tab=readme-ov-file#instructions-macos-and-ubuntu-and-container) to install the library from source.

### Running the example
To run an example visual-inertial optimization on the demo data downloaded following [download demo data](#download-demo-data) (Here the initial estimation file in the demo is from a run of [OpenVINS](https://docs.openvins.com/)):
```bash
python -m example_vi_optimization --output demo_outputs/vi_optim \
       --vrs demo/sequence_1_18/raw_data/sequence_1_18.vrs \
       --estimate demo/estimate/sequence_1_18.txt
```
<p align="center">
  <img src="assets/optimized_result_colmap.png" width="300"/><br/>
  <em>Figure 2: Optimized trajectory in COLMAP visualizer</em>
</p>

## BibTeX citation
```bibtex
@InProceedings{Krishnan_2025_ICCV,
  author    = {Krishnan, Anusha and
               Liu, Shaohui and
               Sarlin, Paul-Edouard and
               Gentilhomme, Oscar and
               Caruso, David and
               Monge, Maurizio and
               Newcombe, Richard and
               Engel, Jakob and
               Pollefeys, Marc},
  title     = {Benchmarking Egocentric Visual-Inertial SLAM at City Scale},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2025}
}
```

## License
The dataset, documentation, and other non-code content in this project are licensed under the
[Creative Commons Attribution 4.0 International License](LICENSE-CC-BY).

The code in this repository is licensed under the [MIT License](LICENSE).
