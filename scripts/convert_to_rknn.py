
from pathlib import Path
import sys, os

from rknn.api import RKNN


# Project paths
ROOT = Path(__file__).resolve().parents[1]

ONNX_MODEL = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
CALIBRATION_DATASET = ROOT / "dataset" / "calibration.txt"
OUTPUT_MODEL = ROOT / "models" / "face_detection_yunet_2023mar.rknn"


def validate_inputs():
    """Validate model and calibration dataset before conversion."""

    if not ONNX_MODEL.is_file():
        raise FileNotFoundError(f"ONNX model not found: {ONNX_MODEL}")

    if not CALIBRATION_DATASET.is_file():
        raise FileNotFoundError(
            f"Calibration dataset not found: {CALIBRATION_DATASET}"
        )

    with CALIBRATION_DATASET.open("r", encoding="utf-8") as file:
        image_paths = [
            Path(line.strip())
            for line in file
            if line.strip()
        ]

    if not image_paths:
        raise ValueError("Calibration dataset is empty.")

    missing_images = [
        path for path in image_paths
        if not path.is_file()
    ]

    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} calibration images are missing. "
            f"First missing image: {missing_images[0]}"
        )

    print(f"ONNX model: {ONNX_MODEL}")
    print(f"Calibration images: {len(image_paths)}")
    print(f"Output model: {OUTPUT_MODEL}")

    return len(image_paths)


def check_status(status, operation):
    """Raise an exception if an RKNN operation fails."""

    if status != 0:
        raise RuntimeError(
            f"RKNN operation failed: {operation}, status={status}"
        )

    print(f"[OK] {operation}")


def main():
    validate_inputs()

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)

    ARTIFACTS_DIR = ROOT / "artifacts" / "rknn"
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    os.chdir(ARTIFACTS_DIR)

    rknn = RKNN(verbose=True)

    try:
        # 1. Configure target platform and quantization
        print("\n[1/4] Configuring RKNN...")

        ret = rknn.config(
            target_platform="rv1126b",
            mean_values=[[0, 0, 0]],
            std_values=[[1, 1, 1]],
            quantized_dtype="w8a8",
            quantized_algorithm="normal",
            quantized_method="channel",
            quant_img_RGB2BGR=True,
        )
        check_status(ret, "RKNN configuration")

        # 2. Load ONNX model
        print("\n[2/4] Loading ONNX model...")
        
        ret = rknn.load_onnx(
            model=str(ONNX_MODEL),
        )
        
        check_status(ret, "ONNX model loading")

        # 3. Build INT8 model
        print("\n[3/4] Building INT8 model...")

        ret = rknn.build(
            do_quantization=True,
            dataset=str(CALIBRATION_DATASET),
        )
        check_status(ret, "INT8 model build")

        # 4. Export RKNN model
        print("\n[4/4] Exporting RKNN model...")

        ret = rknn.export_rknn(str(OUTPUT_MODEL))
        check_status(ret, "RKNN model export")

        print("\nConversion completed successfully.")
        print(f"RKNN model: {OUTPUT_MODEL}")
        print(f"Model size: {OUTPUT_MODEL.stat().st_size / (1024 * 1024):.2f} MB")

    finally:
        rknn.release()
        print("\nRKNN resources released.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
