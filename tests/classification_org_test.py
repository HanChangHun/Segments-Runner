"""Classify the sample image or pass --model MODEL --labels LABELS --image IMAGE."""

import argparse
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEST_DATA = ROOT / "src" / "segments_runner" / "test_data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Edge TPU classifier (default: bundled MobileNet V2)")
    parser.add_argument("--labels", type=Path, help="Class labels for the supplied model")
    parser.add_argument("--image", type=Path, default=TEST_DATA / "parrot.jpg", help="Input image")
    args = parser.parse_args()
    if (args.model is None) != (args.labels is None):
        parser.error("Specify --model and --labels together or use the bundled ImageNet example.")
    model = args.model or ROOT / "models" / "mobilenet_v2_edgetpu.tflite"
    label_file = args.labels or TEST_DATA / "imagenet_labels.txt"
    for path in (model, label_file, args.image):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    from PIL import Image
    from pycoral.adapters import classify, common
    from pycoral.utils.dataset import read_label_file
    from pycoral.utils.edgetpu import make_interpreter

    labels = read_label_file(str(label_file))
    interpreter = make_interpreter(str(model))
    interpreter.allocate_tensors()

    size = common.input_size(interpreter)
    with Image.open(args.image) as source:
        image = source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    common.set_input(interpreter, image)

    # Run inference
    print("----INFERENCE TIME----")
    print(
        "Note: The first inference on Edge TPU is slow because it includes",
        "loading the model into Edge TPU memory.",
    )
    for _ in range(10):
        start = time.perf_counter()
        interpreter.invoke()
        inference_time = time.perf_counter() - start
        classes = classify.get_classes(interpreter, 1, 0.0)
        print("%.1fms" % (inference_time * 1000))

    print("-------RESULTS--------")
    for c in classes:
        print("%s: %.5f" % (labels.get(c.id, c.id), c.score))


if __name__ == "__main__":
    main()
