
#!/usr/bin/env python3

from pathlib import Path
import argparse
import random

import cv2

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
def letterbox(image, size=640):
    height, width = image.shape[:2]

    scale = min(size / width, size / height)
    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
    )

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:new_height, :new_width] = resized

    return canvas, scale

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Prepare YuNet calibration datasets for RKNN."
    )

    parser.add_argument(
        "--input-size",
        type=int,
        default=640,
        help="Square model input size (default: 640)"
    )
    
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[100, 300, 500, 1000],
        help="Calibration dataset sizes (default: 100 300 500 1000).",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        default=ROOT / "dataset/wider_face_split/wider_face_train_bbx_gt.txt",
    )

    parser.add_argument(
        "--image-dir",
        type=Path,
        default=ROOT / "dataset/WIDER_train/images",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "dataset/calibration_images",
    )

    parser.add_argument(
        "--list-dir",
        type=Path,
        default=ROOT / "dataset",
        help="Directory for calibration_N.txt files.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting existing generated files.",
    )

    return parser.parse_args()

def load_image_paths(annotation_file: Path) -> list[str]:
    with annotation_file.open("r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    paths = []
    i = 0

    while i < len(lines):
        image_path = lines[i]
        i += 1

        if i >= len(lines):
            raise ValueError(f"Missing face count after {image_path}")

        try:
            num_faces = int(lines[i])
        except ValueError as exc:
            raise ValueError(
                f"Invalid face count after {image_path}: {lines[i]}"
            ) from exc

        i += 1

        if num_faces < 0:
            raise ValueError(f"Negative face count: {image_path}")

        # WIDER FACE stores one placeholder bbox for zero-face images.
        bbox_lines = max(num_faces, 1)

        if i + bbox_lines > len(lines):
            raise ValueError(f"Incomplete annotations: {image_path}")

        i += bbox_lines
        paths.append(image_path)

    return paths

def main():
    args = parse_arguments()

    if not args.annotations.is_file():
        raise FileNotFoundError(args.annotations)

    if not args.image_dir.is_dir():
        raise NotADirectoryError(args.image_dir)

    if not args.sizes or any(size <= 0 for size in args.sizes):
        raise ValueError("All calibration sizes must be positive.")

    sizes = sorted(set(args.sizes))
    required = max(sizes)

    image_paths = load_image_paths(args.annotations)

    rng = random.Random(args.seed)
    rng.shuffle(image_paths)

    selected = []
    skipped = 0

    # Find enough valid images before generating output.
    for relative_path in image_paths:
        image_path = args.image_dir / relative_path

        if not image_path.is_file():
            skipped += 1
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            skipped += 1
            continue

        selected.append((image_path, image))

        if len(selected) == required:
            break

    if len(selected) < required:
        raise RuntimeError(
            f"Not enough valid images: {len(selected)}/{required}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.list_dir.mkdir(parents=True, exist_ok=True)

    # Check whether generated files already exist.
    output_files = [
        args.list_dir / f"calibration_{size}.txt"
        for size in sizes
    ]

    output_files += [
        args.output_dir / f"{i:05d}.png"
        for i in range(required)
    ]

    existing = [path for path in output_files if path.exists()]

    if existing and not args.force:
        raise FileExistsError(
            "Output files already exist. Use --force to overwrite them."
        )

    generated_paths = []

    for i, (_, image) in enumerate(selected):
        canvas, _ = letterbox(image, size=args.input_size)

        output_path = (args.output_dir / f"{i:05d}.png").resolve()

        if not cv2.imwrite(str(output_path), canvas):
            raise RuntimeError(f"Failed to save {output_path}")

        generated_paths.append(output_path)

    for size in sizes:
        list_path = args.list_dir / f"calibration_{size}.txt"

        with list_path.open("w", encoding="utf-8") as file:
            for path in generated_paths[:size]:
                file.write(f"{path}\n")

    print(f"Calibration images generated: {required}")
    print(f"Skipped invalid/missing images: {skipped}")
    print(f"Random seed: {args.seed}")
    print(f"Sizes: {sizes}")
    print(f"Image directory: {args.output_dir}")

    for size in sizes:
        print(f"Created: {args.list_dir / f'calibration_{size}.txt'}")


if __name__ == "__main__":
    main()
