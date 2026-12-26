# SegmentsRunner

**SegmentsRunner** is a Python module that sequentially executes one or more Edge TPU models split into multiple segments. It supports both classification and detection workflows.

## Installation

### Instal Package (Pip)

```sh
pip install segments-runner
```

### Install Package (Source)

1. **Clone the Repository**  

   ```shell
   git clone https://github.com/HanChangHun/edgetpu-segments-runner.git
   cd edgetpu-segments-runner
   ```

2. **Install the Package**  
   Since the project uses a `pyproject.toml` file, you can install it locally with:

   ```shell
   pip install .
   ```

### Install Using `uv`

From the cloned repository, use a compatible Python environment with access
to the Coral packages. The dependencies are declared in [pyproject.toml](pyproject.toml).

```sh
uv pip install .
```

## Usage Examples

Pass a non-empty sequence of model paths in execution order. Each input
after the first segment must match an earlier output by tensor name.
Use `input_file` when the optional `test_data/parrot.jpg` sample is absent.
If a delegate path contains `_ce`, supply the base model names. The runner
opens the corresponding `_c` and `_e` files and caches each segment once.

`invoke_all()` runs the whole chain. For scheduling one segment at a time,
`invoke_and_next()` returns `0` while segments remain and `1` after the
last segment, resetting the index for the next image. `invoke_idx(i, profile=True)`
returns input transfer, execution, and output transfer times in milliseconds.

### Classification Example

Below is a quick example of running two classification model segments on a single image:

```python
from pathlib import Path
from segments_runner import SegmentsRunner

# Paths to two classification model segments and a label file
model_paths = [
    Path("model_segment1.tflite"),
    Path("model_segment2.tflite")
]
labels_path = "labels.txt"

# Initialize the runner
runner = SegmentsRunner(
    model_paths=model_paths,
    labels_path=labels_path,
    input_file="test_image.jpg"
)

# Invoke all segments
runner.invoke_all(task="classification")

# Retrieve classification results
results = runner.get_result(top_n=3)  # Top 3 classes
print("Classification Results:", results)
```

### Detection Example

For object detection, simply specify `task="detection"` when invoking and call `get_result(detection=True)`:

```python
from pathlib import Path
from segments_runner import SegmentsRunner

# Paths to two detection model segments and a COCO label file
model_paths = [
    Path("detection_segment1.tflite"),
    Path("detection_segment2.tflite")
]
labels_path = "coco_labels.txt"

# Initialize the runner
runner = SegmentsRunner(
    model_paths=model_paths,
    labels_path=labels_path,
    input_file="sample_image.jpg"
)

# Invoke all segments for detection
runner.invoke_all(task="detection")

# Retrieve detection results with a threshold
detection_results = runner.get_result(
    detection=True,
    score_threshold=0.5
)

# Print detected objects
for obj in detection_results:
    label_name = runner.labels.get(obj.id, obj.id)
    print(f"Detected {label_name} with score {obj.score:.2f} at {obj.bbox}")
```

## Offline tests

Run `python -B -m pytest -p no:cacheprovider` from the project root with
pytest, NumPy, and Pillow available. Mock interpreters exercise segment
execution, caching, and result handling without models or a device. The
PyCoral geometry checks and sample image check require their respective
dependencies. Running real models requires PyCoral and TensorFlow Lite.
