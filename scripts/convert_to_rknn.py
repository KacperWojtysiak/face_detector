
#!/usr/bin/env python3

from pathlib import Path
import argparse
import json
import os
import sys

from rknn.api import RKNN


ROOT = Path(__file__).resolve().parents[1]


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Convert YuNet ONNX model to RKNN."
    )

    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Output model name without extension.",
    )
    
    parser.add_argument(
    "--input-size",
    type=int,
    default=640,
    help="Square model input size (default: 640)"
    )
    
    parser.add_argument(
        "--quantize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable quantization (default: enabled).",
    )

    parser.add_argument(
        "--algorithm",
        choices=["normal", "mmse", "kl_divergence"],
        default="normal",
        help="Quantization algorithm (default: normal).",
    )

    parser.add_argument(
        "--method",
        choices=["channel", "layer"],
        default="channel",
        help="Quantization method (default: channel).",
    )

    parser.add_argument(
        "--calib",
        type=int,
        default=500,
        help="Number of calibration images (default: 500).",
    )

    parser.add_argument(
        "--rgb2bgr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable RGB to BGR conversion (default: enabled).",
    )

    parser.add_argument(
        "--opt-level",
        type=int,
        choices=[0, 1, 2, 3],
        default=3,
        help="RKNN optimization level (default: 3).",
    )

    parser.add_argument(
        "--onnx",
        type=Path,
        default=ROOT / "models/face_detection_yunet_2023mar.onnx",
        help="Input ONNX model.",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Calibration dataset list. Defaults to calibration_N.txt.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "models",
        help="Output directory for RKNN model and metadata.",
    )

    return parser.parse_args()


def check_status(status, operation):
    if status != 0:
        raise RuntimeError(f"{operation} failed with status {status}")

    print(f"{operation}: OK")


def main():
    args = parse_arguments()
    if args.input_size <= 0:
        raise ValueError("--input-size must be positive.")

    if args.quantize and args.calib <= 0:
        raise ValueError("--calib must be positive.")

    if not args.onnx.is_file():
        raise FileNotFoundError(args.onnx)

    dataset = args.dataset or (
        ROOT / "dataset" / f"calibration_{args.calib}.txt"
    )

    if args.quantize:
        if not dataset.is_file():
            raise FileNotFoundError(dataset)

        with dataset.open("r", encoding="utf-8") as file:
            image_paths = [
                Path(line.strip())
                for line in file
                if line.strip()
            ]

        if not image_paths:
            raise ValueError("Calibration dataset is empty.")

        missing = [path for path in image_paths if not path.is_file()]

        if missing:
            raise FileNotFoundError(
                f"Missing calibration images: {missing[:5]}"
            )

        if len(image_paths) != args.calib:
            raise ValueError(
                f"Expected {args.calib} calibration images, "
                f"found {len(image_paths)}."
            )

    variant = (
        f"int8_{args.algorithm}_{args.method}"
        f"_n{args.calib}_{args.input_size}"
        + ("" if args.rgb2bgr else "_noswap")
        if args.quantize
        else f"unquantized_{args.input_size}"
    )

    model_name = args.name or f"face_detection_yunet_2023mar_{variant}"

    if Path(model_name).name != model_name or Path(model_name).suffix:
        raise ValueError("--name must be a filename without extension or path.")

    output_model = args.output_dir / f"{model_name}.rknn"

    artifacts_dir = ROOT / "artifacts" / "rknn" / variant

    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if output_model.exists():
        raise FileExistsError(
            f"Output already exists: {output_model}"
        )

    previous_cwd = Path.cwd()
    rknn = RKNN(verbose=True)

    try:
        os.chdir(artifacts_dir)

        ret = rknn.config(
            target_platform="rv1126b",
            mean_values=[[0, 0, 0]],
            std_values=[[1, 1, 1]],
            quantized_dtype="w8a8",
            quantized_algorithm=args.algorithm,
            quantized_method=args.method,
            quant_img_RGB2BGR=args.rgb2bgr,
            optimization_level=args.opt_level,
        )
        check_status(ret, "RKNN configuration")
        
        ret = rknn.load_onnx(model=str(args.onnx.resolve()))
        check_status(ret, "ONNX model loading")

        ret = rknn.build(
            do_quantization=args.quantize,
            dataset=str(dataset.resolve()) if args.quantize else None,
        )
        check_status(ret, "Model build")

        ret = rknn.export_rknn(str(output_model.resolve()))
        check_status(ret, "Model export")

        settings = {
            "input_size": args.input_size,
            "variant": variant,
            "onnx_model": str(args.onnx.resolve()),
            "quantize": args.quantize,
            "num_calib": args.calib if args.quantize else None,
            "algorithm": args.algorithm if args.quantize else None,
            "method": args.method if args.quantize else None,
            "quant_img_RGB2BGR": args.rgb2bgr,
            "optimization_level": args.opt_level,
            "model_size_bytes": output_model.stat().st_size,
        }

        output_model.with_suffix(".json").write_text(
            json.dumps(settings, indent=2),
            encoding="utf-8",
        )

        print(f"\nModel exported: {output_model}")
        print(f"Model size: {output_model.stat().st_size:,} bytes")
        print(f"Metadata: {output_model.with_suffix('.json')}")

    finally:
        rknn.release()
        os.chdir(previous_cwd)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
