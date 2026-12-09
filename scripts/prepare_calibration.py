
#!/usr/bin/env python3

from pathlib import Path
import random
import cv2

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "dataset/wider_face_split/wider_face_train_bbx_gt.txt"
IMAGE_DIR = ROOT / "dataset/WIDER_train/images"
OUTPUT = ROOT / "dataset/calibration.txt"

NUM_IMAGES = 500
SEED = 42

def load_image_paths(annotation_file: Path) -> list[str]:
    with annotation_file.open("r") as file:
        lines = [line.strip() for line in file if line.strip()]

    paths = []
    i = 0

    while i < len(lines):
        image_path = lines[i]
        i += 1

        if i >= len(lines):
            break

        try:
            num_faces = int(lines[i])
        except ValueError as exc:
            raise ValueError(
                f"Invalid face count after image {image_path}: "
                f"{lines[i]!r}"
            ) from exc

        i += 1 + max(num_faces, 1)
        paths.append(image_path)

    return paths

def main():
    random.seed(SEED)

    image_paths = load_image_paths(ANNOTATIONS)

    random.shuffle(image_paths)

    selected = []
    skipped = 0

    for relative_path in image_paths:
        image_path = IMAGE_DIR / relative_path

        if not image_path.is_file():
            skipped += 1
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            skipped += 1
            continue

        selected.append(image_path.resolve())

        if len(selected) == NUM_IMAGES:
            break

    if len(selected) < NUM_IMAGES:
        raise RuntimeError(
            f"Only {len(selected)} valid images found; "
            f"{NUM_IMAGES} required."
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w") as file:
        for path in selected:
            file.write(f"{path}\n")

    print(f"Calibration images: {len(selected)}")
    print(f"Skipped images: {skipped}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
