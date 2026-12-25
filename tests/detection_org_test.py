"""Run an Edge TPU detector with --model MODEL --labels LABELS [--output RESULT.jpg]."""

import argparse
import time
from pathlib import Path


TEST_DATA = Path(__file__).resolve().parents[1] / "src" / "segments_runner" / "test_data"


def draw_objects(draw, objs, labels):
    """Draws the bounding box and label for each object."""
    for obj in objs:
        bbox = obj.bbox
        draw.rectangle(
            [(bbox.xmin, bbox.ymin), (bbox.xmax, bbox.ymax)], outline="red"
        )
        draw.text(
            (bbox.xmin + 10, bbox.ymin + 10),
            "%s\n%.2f" % (labels.get(obj.id, obj.id), obj.score),
            fill="red",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Edge TPU detector (not bundled)")
    parser.add_argument("--labels", required=True, type=Path, help="Labels matching the detector")
    parser.add_argument("--image", type=Path, default=TEST_DATA / "face.jpg", help="Input image")
    parser.add_argument("--output", type=Path, help="Save an annotated image to a new file")
    args = parser.parse_args()
    for path in (args.model, args.labels, args.image):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if args.output is not None:
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        if not args.output.parent.is_dir():
            parser.error(f"Output directory not found: {args.output.parent}")

    from PIL import Image, ImageDraw
    from pycoral.adapters import common, detect
    from pycoral.utils.dataset import read_label_file
    from pycoral.utils.edgetpu import make_interpreter

    labels = read_label_file(str(args.labels))
    interpreter = make_interpreter(str(args.model))
    interpreter.allocate_tensors()

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    _, scale = common.set_resized_input(
        interpreter,
        image.size,
        lambda size: image.resize(size, Image.Resampling.LANCZOS),
    )
    print(f"scale: {scale}")

    print("----INFERENCE TIME----")
    print(
        "Note: The first inference is slow because it includes",
        "loading the model into Edge TPU memory.",
    )
    for _ in range(5):
        start = time.perf_counter()
        interpreter.invoke()
        inference_time = time.perf_counter() - start
        objs = detect.get_objects(interpreter, 0.4, scale)
        print("%.2f ms" % (inference_time * 1000))

    print("-------RESULTS--------")
    if not objs:
        print("No objects detected")

    for obj in objs:
        print(labels.get(obj.id, obj.id))
        print("  id:    ", obj.id)
        print("  score: ", obj.score)
        print("  bbox:  ", obj.bbox)

    if args.output is not None:
        draw_objects(ImageDraw.Draw(image), objs, labels)
        with args.output.open("xb") as output:
            image.save(output)
        print(f"Detection result saved to {args.output}")


if __name__ == "__main__":
    main()
