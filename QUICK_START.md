# Quick Start

This guide covers the local Python environment, WIDER FACE calibration dataset
preparation, and YuNet ONNX-to-RKNN conversion for the Rockchip RV1126B.

## 1. Create the Python environment

The project uses Python 3.12 and the dependencies listed in `requirements.txt`.

```bash
# Create a virtual environment
python3.12 -m venv .venv

# Activate the environment
source .venv/bin/activate

# Upgrade pip
python -m pip install --upgrade pip

# Install project dependencies
python -m pip install -r requirements.txt
```

Check the Python version and installed packages:

```bash
python --version
python -m pip list
```

To leave the virtual environment:

```bash
deactivate
```

## 2. Prepare the calibration dataset

Download and extract the **WIDER FACE training dataset**. With the default
script settings, the expected input files are:

```text
dataset/
└── WIDER_train/
    ├── wider_face_train_bbx_gt.txt
    └── images/
        ├── 0--Parade/
        ├── 1--Handshaking/
        └── ...
```

Generate the default calibration datasets (100, 300, 500, and 1000 images):

```bash
python scripts/prepare_calibration.py --force
```

The script reads the WIDER FACE annotations, selects images deterministically
(using seed `42` by default), applies letterbox preprocessing, and writes
processed PNG files and calibration image lists.

Expected output:

```text
dataset/
├── calibration_images/
│   ├── 00000.png
│   ├── 00001.png
│   └── ...
├── calibration_100.txt
├── calibration_300.txt
├── calibration_500.txt
└── calibration_1000.txt
```

Each `calibration_N.txt` file contains absolute paths to the processed images.

### Custom dataset

For example, generate datasets containing 200, 500, and 1000 images:

```bash
python scripts/prepare_calibration.py \
    --sizes 200 500 1000 \
    --seed 123 \
    --force
```

Useful options:

| Option | Default | Description |
|---|---:|---|
| `--sizes` | `100 300 500 1000` | Number of images in each generated dataset |
| `--input-size` | `640` | Square output image size |
| `--seed` | `42` | Random selection seed |
| `--annotations` | WIDER FACE training annotations | Annotation file path |
| `--image-dir` | `dataset/WIDER_train/images` | Source image directory |
| `--output-dir` | `dataset/calibration_images` | Processed image directory |
| `--list-dir` | `dataset` | Destination for calibration lists |
| `--force` | disabled | Allow overwriting existing outputs |

## 3. Convert ONNX to RKNN

The converter uses the ONNX model and a calibration list to build an RKNN
model for the RV1126B.

Example: standard INT8 quantization with 500 calibration images:

```bash
python scripts/convert_to_rknn.py \
    --name yunet_640_normal_500 \
    --algorithm normal \
    --method channel \
    --calib 500
```

Example: MMSE quantization with 100 calibration images:

```bash
python scripts/convert_to_rknn.py \
    --name yunet_mmse_100 \
    --algorithm mmse \
    --method channel \
    --calib 100
```

Example: KL-divergence quantization:

```bash
python scripts/convert_to_rknn.py \
    --name yunet_kl_500 \
    --algorithm kl_divergence \
    --method channel \
    --calib 500
```

The converter selects `dataset/calibration_<N>.txt` based on `--calib` by
default. Use `--dataset` to provide a different calibration list explicitly.

### Converter options

| Option | Default | Description |
|---|---:|---|
| `--name` | generated automatically | Output model name, without extension |
| `--input-size` | `640` | Experiment input-size setting |
| `--quantize` / `--no-quantize` | `--quantize` | Enable or disable quantization |
| `--algorithm` | `normal` | `normal`, `mmse`, or `kl_divergence` |
| `--method` | `channel` | `channel` or `layer` |
| `--calib` | `500` | Calibration dataset size |
| `--rgb2bgr` / `--no-rgb2bgr` | `--rgb2bgr` | Enable or disable RGB-to-BGR conversion |
| `--opt-level` | `3` | RKNN optimization level |
| `--onnx` | project YuNet ONNX model | Input ONNX file |
| `--dataset` | selected from `--calib` | Calibration list path |
| `--output-dir` | `models` | Output directory |

The converter creates two files:

```text
models/
├── <model_name>.rknn
└── <model_name>.json
```

The JSON file stores the conversion configuration and model metadata.

## 4. Important input-size note

Changing `--input-size` does **not** resize or modify the ONNX graph.
The current YuNet ONNX model has a fixed input shape of `640 × 640`.

To use another resolution, the ONNX graph must first be adapted and validated.
The ONNX input shape, calibration image dimensions, RKNN input shape, and
runtime preprocessing must all match. Do not treat a model named
`yunet_512_...` as a true 512 × 512 model unless its ONNX graph was actually
changed and the resulting RKNN input shape was verified.

Calibration preprocessing must also match the preprocessing used during
inference.

## 5. Inspect available arguments

Both scripts provide command-line help:

```bash
python scripts/prepare_calibration.py --help
python scripts/convert_to_rknn.py --help
```

## 6. Typical workflow

1. Create and activate `.venv`.
2. Install dependencies from `requirements.txt`.
3. Download and extract WIDER FACE training data.
4. Run `prepare_calibration.py`.
5. Run `convert_to_rknn.py` with the selected calibration size and quantization settings.
6. Copy the generated `.rknn` model to the RV1126B and validate it on the target.
