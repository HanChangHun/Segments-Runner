"""Run a chain of Edge TPU model segments with optional cache interpreters."""

import time
from collections import namedtuple
from numbers import Integral
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from PIL import Image


Class = namedtuple("Class", ["id", "score"])
Object = namedtuple("Object", ["id", "score", "bbox"])
_Path = Union[str, Path]
_DATA_DIR = Path(__file__).resolve().parent / "test_data"


def _is_ce_mode(delegate_path):
    return bool(delegate_path and "_ce" in str(delegate_path))


def _ce_model_paths(model_path):
    path = Path(model_path)
    return (
        path.with_name(f"{path.stem}_c{path.suffix}"),
        path.with_name(f"{path.stem}_e{path.suffix}"),
    )


def _load_delegate(path, device):
    if not path:
        return None
    try:
        from tflite_runtime.interpreter import load_delegate
    except ImportError as error:
        raise ImportError("A custom delegate requires tflite_runtime") from error
    if device:
        return load_delegate(str(path), {"device": device})
    return load_delegate(str(path))


def _elapsed_ms(start):
    if start is not None:
        return (time.perf_counter() - start) * 1000


def _classification_scores(output, scale, zero_point):
    # Detach scores from the interpreter and widen before subtracting from uint8.
    scores = output.flatten()
    if np.issubdtype(scores.dtype, np.integer):
        return scale * (scores.astype(np.int64) - zero_point)
    return scores


def _resize_rgb(image, size):
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image.resize(size, Image.Resampling.LANCZOS)


def _detection_outputs(interpreter):
    """Normalize the signature and both positional SSD output layouts."""
    get_signatures = getattr(interpreter, "_get_full_signature_list", None)
    signatures = get_signatures() if get_signatures else None
    if signatures:
        if len(signatures) != 1:
            raise ValueError("Only support model with one signature.")
        try:
            outputs = next(iter(signatures.values()))["outputs"]
            indices = [outputs[f"output_{i}"] for i in range(4)]
        except KeyError as error:
            raise ValueError(f"Missing detection signature field: {error}") from error
        count, scores, class_ids, boxes = (interpreter.tensor(i)() for i in indices)
    else:
        from pycoral.adapters import common

        if len(interpreter.get_output_details()) < 4:
            raise ValueError("Detection requires four output tensors")
        first, second, third, fourth = (
            common.output_tensor(interpreter, i) for i in range(4)
        )
        # A single detection can make both the count and class tensor size 1.
        if first.ndim == 3 and first.shape[-1] == 4:
            boxes, class_ids, scores, count = first, second, third, fourth
        else:
            scores, boxes, count, class_ids = first, second, third, fourth

    if boxes.ndim != 3 or boxes.shape[0] != 1 or boxes.shape[-1] != 4:
        raise ValueError("Expected detection boxes shaped [1, N, 4]")
    if any(tensor.ndim != 2 or tensor.shape[0] != 1 for tensor in (class_ids, scores)):
        raise ValueError("Expected detection classes and scores shaped [1, N]")
    if count.size != 1:
        raise ValueError("Expected a single detection count")
    count = count.item()
    boxes, class_ids, scores = boxes[0], class_ids[0], scores[0]
    if not 0 <= count <= min(len(boxes), len(class_ids), len(scores)) or count != int(count):
        raise ValueError(f"Invalid detection count: {count}")
    return boxes, class_ids, scores, int(count)


class SegmentsRunner:
    def __init__(
        self,
        model_paths: List[_Path],
        labels_path: Optional[_Path] = None,
        input_file: Optional[_Path] = None,
        delegate_path: Optional[_Path] = None,
        device: Optional[str] = None,
    ):
        if isinstance(model_paths, (str, bytes, Path)) or model_paths is None:
            raise TypeError("model_paths must be a sequence of model paths")
        self.model_paths = list(model_paths)
        if not self.model_paths or any(
            not isinstance(path, (str, Path)) or not str(path).strip()
            for path in self.model_paths
        ):
            raise ValueError("model_paths must contain non-empty model paths")

        # Import native dependencies only when constructing a runner.
        try:
            from pycoral.adapters import common
            from pycoral.utils.dataset import read_label_file
        except ImportError as error:
            raise ImportError(
                "Running Edge TPU models requires PyCoral and tflite_runtime"
            ) from error

        self.num_segments = len(self.model_paths)
        self.delegate_path = delegate_path
        self.device = device
        self.is_ce_mode = _is_ce_mode(delegate_path)
        self.cur_idx = 0
        self.executing = False
        self.intermediate = {}

        if labels_path is None:
            labels_path = _DATA_DIR / "imagenet_labels.txt"
        self.labels = read_label_file(str(labels_path))
        if input_file is None:
            input_file = _DATA_DIR / "parrot.jpg"
        with Image.open(input_file) as source:
            self.image = source.convert("RGB")

        self.delegate = _load_delegate(delegate_path, device)
        self.make_interpreters()
        self.allocate_tensors_all()

        self.input_details = self.interpreters[0].get_input_details()
        outputs = self.interpreters[-1].get_output_details()
        if not self.input_details or not outputs:
            raise ValueError("Expected an input on the first segment and an output on the last")
        image_input = self.input_details[0]
        shape = image_input["shape"]
        if len(shape) != 4 or shape[0] != 1 or shape[3] != 3 or min(shape[1:3]) <= 0:
            raise ValueError(
                f"Expected an RGB image input shaped [1, height, width, 3], got {shape}"
            )
        self.input_tensor_index = image_input["index"]
        self._dtype = image_input["dtype"]
        self.input_size = common.input_size(self.interpreters[0])
        self.output_details = outputs[0]
        self.scale, self.zero_point = self.output_details["quantization"]

        self.proc_image = self.prepare_classification_image(self.image, self._dtype)
        self.prepare_detection_image(self.image)

    def make_interpreters(self):
        from pycoral.utils.edgetpu import make_interpreter

        self.interpreters = []
        self.cache_interpreters = []
        self.is_cached = [False] * self.num_segments
        options = {"device": self.device} if self.delegate is None else {"delegate": self.delegate}
        for path in self.model_paths:
            if self.is_ce_mode:
                cache_path, path = _ce_model_paths(path)
                self.cache_interpreters.append(make_interpreter(str(cache_path), **options))
            self.interpreters.append(make_interpreter(str(path), **options))

    def allocate_tensors_all(self):
        for interpreter in self.cache_interpreters + self.interpreters:
            interpreter.allocate_tensors()

    def set_image(self, new_img: Image.Image, detection=False):
        if detection:
            self.prepare_detection_image(new_img)
            self.proc_image = None
        else:
            self.proc_image = self.prepare_classification_image(new_img, self._dtype)
            self.det_scale = None
        self.image = new_img

    def prepare_classification_image(self, image: Image.Image, dtype):
        resized = _resize_rgb(image, self.input_size)
        return np.asarray(resized, dtype=dtype)[np.newaxis, :]

    def prepare_detection_image(self, image: Image.Image):
        from pycoral.adapters import common

        _, self.det_scale = common.set_resized_input(
            self.interpreters[0],
            image.size,
            lambda size: _resize_rgb(image, size),
        )

    def _check_index(self, idx):
        if not isinstance(idx, Integral) or not 0 <= idx < self.num_segments:
            raise IndexError(f"Invalid segment index {idx!r} for {self.num_segments} segments")

    def invoke_caching_idx(self, idx, profile=False):
        """Cache a segment once, marking it ready only after a successful invoke."""
        self._check_index(idx)
        if not self.is_ce_mode or self.is_cached[idx]:
            return
        duration = self.invoke_interpreter(self.cache_interpreters[idx], profile=profile)
        self.is_cached[idx] = True
        return duration

    def invoke_all(self, task=None, profile=False):
        self.cur_idx = 0
        for _ in range(self.num_segments):
            self.invoke_and_next(task=task, profile=profile)

    def invoke_and_next(self, task=None, profile=False):
        durations = self.invoke_idx(self.cur_idx, task=task, profile=profile)
        if profile:
            h2d, execution, d2h = durations
            print(f"[SegmentsRunner] h2d: {h2d}, exec: {execution}, d2h: {d2h}")

        self.cur_idx += 1
        if self.cur_idx == self.num_segments:
            self.cur_idx = 0
            return 1
        return 0

    def invoke_idx(self, idx, task=None, profile=False):
        self._check_index(idx)
        if task not in (None, "classification", "detection"):
            raise ValueError(f"Unknown task: {task!r}")
        self.executing = True
        try:
            if self.is_ce_mode:
                cache_dur = self.invoke_caching_idx(idx, profile=profile)
                if profile:
                    print(f"[SegmentsRunner] cache: {cache_dur}")

            interpreter = self.interpreters[idx]
            h2d_dur = self.set_input(idx, task=task, profile=profile)
            exec_dur = self.invoke_interpreter(interpreter, profile=profile)
            d2h_dur = self.store_output_tensors(interpreter, profile=profile)
        except Exception:
            self.executing = False
            raise

        self.executing = idx < self.num_segments - 1
        if profile:
            return h2d_dur, exec_dur, d2h_dur

    def set_input(self, idx, task=None, profile=False):
        self._check_index(idx)
        start = time.perf_counter() if profile else None
        if idx == 0:
            # Skip connections may span several segments, but never two runs.
            self.intermediate.clear()
            self.set_initial_input(task=task)
        else:
            self.set_intermediate_input(self.interpreters[idx])
        return _elapsed_ms(start)

    def set_initial_input(self, task=None):
        if task == "detection":
            if self.det_scale is None:
                self.prepare_detection_image(self.image)
            return
        if self.proc_image is None:
            self.proc_image = self.prepare_classification_image(self.image, self._dtype)
        self.interpreters[0].set_tensor(self.input_tensor_index, self.proc_image)
        # Classification overwrites the input populated by set_resized_input.
        self.det_scale = None

    def set_intermediate_input(self, interpreter):
        inputs = interpreter.get_input_details()
        missing = [item["name"] for item in inputs if item["name"] not in self.intermediate]
        if missing:
            raise ValueError(f"Missing intermediate input tensors: {', '.join(missing)}")
        for item in inputs:
            interpreter.set_tensor(item["index"], self.intermediate[item["name"]])

    def invoke_interpreter(self, interpreter, profile=False):
        start = time.perf_counter() if profile else None
        interpreter.invoke()
        return _elapsed_ms(start)

    def store_output_tensors(self, interpreter, profile=False):
        start = time.perf_counter() if profile else None
        for item in interpreter.get_output_details():
            self.intermediate[item["name"]] = interpreter.get_tensor(item["index"])
        return _elapsed_ms(start)

    def get_result(self, top_n=1, detection=False, score_threshold=0.4):
        if detection:
            result = self.get_detection_result(score_threshold)
        else:
            result = self.get_classification_result(top_n)
        self.intermediate.clear()
        return result

    def get_classification_result(self, top_n=1):
        if not isinstance(top_n, Integral) or top_n < 1:
            raise ValueError("top_n must be a positive integer")
        from pycoral.adapters import classify

        output = self.interpreters[-1].tensor(self.output_details["index"])()
        scores = _classification_scores(output, self.scale, self.zero_point)
        classes = classify.get_classes_from_scores(scores, top_n, score_threshold=0.0)
        return {self.labels.get(c.id, c.id): float(c.score) for c in classes}

    def get_detection_result(self, score_threshold=0.4):
        from pycoral.adapters.detect import BBox

        if self.det_scale is None:
            raise ValueError("Prepare detection input with task='detection' before reading results")
        boxes, class_ids, scores, count = _detection_outputs(self.interpreters[-1])
        width, height = self.input_size
        scale_w, scale_h = self.det_scale
        sx, sy = width / scale_w, height / scale_h

        def make_object(i):
            ymin, xmin, ymax, xmax = boxes[i]
            return Object(
                id=int(class_ids[i]),
                score=float(scores[i]),
                bbox=BBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax).scale(sx, sy).map(int),
            )

        return [make_object(i) for i in range(count) if scores[i] >= score_threshold]
