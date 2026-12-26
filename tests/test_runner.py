"""Exercise SegmentsRunner through its public API without native libraries or files."""

import io
import sys
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from PIL import Image

from segments_runner import SegmentsRunner
import segments_runner.segments_runner as sr


def interpreter(inputs=("image",), outputs=None, shape=(1, 2, 4, 3)):
    """Give inputs and outputs distinct tensor indices, independent of their names."""
    if outputs is None:
        outputs = {"scores": np.array([[128, 192, 96]], dtype=np.uint8)}
    tensors = dict(enumerate(outputs.values(), 20))
    model = Mock(spec=[
        "allocate_tensors", "get_input_details", "get_output_details",
        "get_tensor", "set_tensor", "tensor", "invoke",
    ])
    model.get_input_details.return_value = [
        {"name": name, "index": i, "dtype": np.uint8, "shape": np.array(shape)}
        for i, name in enumerate(inputs, 5)
    ]
    model.get_output_details.return_value = [
        {"name": name, "index": i, "dtype": data.dtype, "quantization": (1 / 256, 128)}
        for i, (name, data) in enumerate(outputs.items(), 20)
    ]
    model.get_tensor.side_effect = lambda i: tensors[i].copy()
    model.tensor.side_effect = lambda i: lambda: tensors[i]
    return model


@pytest.fixture
def coral(monkeypatch):
    """Scope all native module doubles to the current test."""
    def resize(model, image_size, resize_image):
        model.set_tensor(5, np.asarray(resize_image((4, 2)))[None, :])
        return None, (4 / image_size[0], 2 / image_size[1])

    common = SimpleNamespace(
        input_size=lambda model: (4, 2),
        set_resized_input=Mock(side_effect=resize),
        output_tensor=lambda model, i: model.get_tensor(model.get_output_details()[i]["index"]),
    )
    api = SimpleNamespace(
        common=common,
        classify=SimpleNamespace(get_classes_from_scores=Mock()),
        BBox=Mock(),
        make_interpreter=Mock(),
        read_label_file=Mock(return_value={1: "bird"}),
        load_delegate=Mock(),
    )
    for name in (
        "pycoral.adapters", "pycoral.adapters.detect", "pycoral.utils.dataset",
        "pycoral.utils.edgetpu", "tflite_runtime.interpreter",
    ):
        monkeypatch.setitem(sys.modules, name, api)
    return api


def runner(coral, *models, **kwargs):
    coral.make_interpreter.side_effect = models
    paths = kwargs.pop("model_paths", [f"segment_{i}.tflite" for i in range(len(models))])
    image = io.BytesIO()
    Image.new("RGB", (8, 8), (1, 2, 3)).save(image, "PNG")
    image.seek(0)
    return SegmentsRunner(paths, input_file=image, **kwargs)


def test_named_tensors_cross_segment_boundaries_and_results_reset(coral):
    a = np.array([8])
    b = np.array([9])
    c = np.array([10])
    first = interpreter(outputs={"a": a, "skip": b})
    middle = interpreter(inputs=("a",), outputs={"c": c})
    last = interpreter(inputs=("c", "skip"))
    chain = runner(coral, first, middle, last, device="usb:0")
    for i, model in enumerate((first, middle, last)):
        model.allocate_tensors.assert_called_once_with()
        assert coral.make_interpreter.call_args_list[i] == call(
            f"segment_{i}.tflite", device="usb:0"
        )
    coral.load_delegate.assert_not_called()
    assert Path(coral.read_label_file.call_args[0][0]).name == "imagenet_labels.txt"
    assert chain.invoke_and_next() == 0
    assert (chain.cur_idx, chain.executing) == (1, True)
    index, image = first.set_tensor.call_args[0]
    assert index == 5 and image.shape == (1, 2, 4, 3) and image.dtype == np.uint8
    np.testing.assert_array_equal(image[0, 0, 0], [1, 2, 3])
    assert chain.invoke_and_next() == 0
    middle.set_tensor.assert_called_once_with(5, a)
    assert chain.invoke_and_next() == 1
    assert last.set_tensor.call_args_list == [call(5, c), call(6, b)]
    assert (chain.cur_idx, chain.executing) == (0, False)

    classify = coral.classify.get_classes_from_scores
    classify.return_value = [sr.Class(1, 0.25), sr.Class(0, 0.0)]
    assert chain.get_result(top_n=2) == {"bird": 0.25, 0: 0.0}
    args, kwargs = classify.call_args
    np.testing.assert_allclose(args[0], [0.0, 0.25, -0.125])
    assert args[1] == 2 and kwargs == {"score_threshold": 0.0}
    assert chain.intermediate == {}


def test_float_scores_and_normal_delegate(coral):
    output = np.array([[0.1, 0.9]], dtype=np.float32)
    model = interpreter(outputs={"result": output})
    chain = runner(
        coral, model, delegate_path=Path("libedgetpu.so"), labels_path=Path("labels.txt")
    )
    coral.load_delegate.assert_called_once_with("libedgetpu.so")
    coral.make_interpreter.assert_called_once_with(
        "segment_0.tflite", delegate=coral.load_delegate.return_value
    )
    coral.read_label_file.assert_called_once_with("labels.txt")
    assert chain.invoke_caching_idx(0) is None
    chain.invoke_all(task="classification")
    classify = coral.classify.get_classes_from_scores
    classify.return_value = [sr.Class(1, 0.9)]
    assert chain.get_result() == {"bird": 0.9}
    scores = classify.call_args[0][0]
    np.testing.assert_array_equal(scores, output[0])
    assert not np.shares_memory(scores, output)


def test_cache_execution_paths_profile_and_reuse(coral, monkeypatch, capsys):
    ticks = count()
    monkeypatch.setattr(sr, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    cache, execute = interpreter(), interpreter()
    chain = runner(
        coral, cache, execute, model_paths=[Path("nested/a.v1.tflite")],
        delegate_path=Path("libedgetpu_ce.so"), device="pci:0",
    )
    coral.load_delegate.assert_called_once_with("libedgetpu_ce.so", {"device": "pci:0"})
    assert coral.make_interpreter.call_args_list == [
        call(str(Path(f"nested/a.v1_{mode}.tflite")), delegate=coral.load_delegate.return_value)
        for mode in ("c", "e")
    ]
    cache.allocate_tensors.assert_called_once_with()
    execute.allocate_tensors.assert_called_once_with()
    assert chain.invoke_idx(0, profile=True) == (1000, 1000, 1000)
    assert chain.is_cached == [True]
    assert chain.invoke_caching_idx(0, profile=True) is None
    chain.invoke_all(profile=True)
    cache.invoke.assert_called_once_with()
    assert execute.invoke.call_count == 2
    profile = capsys.readouterr().out
    assert "cache: 1000" in profile and "h2d: 1000" in profile


def test_cache_failure_can_be_retried_without_advancing(coral):
    cache, execute = interpreter(), interpreter()
    cache.invoke.side_effect = [RuntimeError("cache failed"), None]
    chain = runner(
        coral, cache, execute, model_paths=["a.tflite"], delegate_path="libedgetpu_ce.so"
    )
    with pytest.raises(RuntimeError, match="cache failed"):
        chain.invoke_and_next()
    assert chain.is_cached == [False]
    assert chain.cur_idx == 0 and not chain.executing
    execute.invoke.assert_not_called()
    assert chain.invoke_and_next() == 1
    assert chain.is_cached == [True]


def test_scheduler_can_warm_up_segments_by_index_then_restart(coral):
    first = interpreter(outputs={"features": np.array([1])})
    last = interpreter(inputs=("features",))
    chain = runner(coral, first, last)
    for index in range(chain.num_segments):
        assert chain.invoke_idx(index, task="classification") is None
    assert chain.cur_idx == 0 and not chain.executing
    chain.invoke_all()
    assert first.invoke.call_count == last.invoke.call_count == 2


def test_default_image_path_is_relative_to_the_package(coral, monkeypatch):
    opened = Mock(return_value=Image.new("RGB", (8, 8)))
    monkeypatch.setattr(sr.Image, "open", opened)
    coral.make_interpreter.return_value = interpreter()
    SegmentsRunner(["model.tflite"])
    opened.assert_called_once_with(Path(sr.__file__).resolve().parent / "test_data" / "parrot.jpg")


def test_missing_tensor_cannot_reuse_previous_run_or_partially_write(coral):
    first = interpreter(outputs={"valid": np.array([1])})
    second = interpreter(inputs=("valid", "missing"))
    chain = runner(coral, first, second)
    chain.intermediate["missing"] = np.array([2])
    with pytest.raises(ValueError, match="missing"):
        chain.invoke_all()
    second.set_tensor.assert_not_called()
    second.invoke.assert_not_called()
    assert chain.cur_idx == 1 and not chain.executing
    chain.intermediate["missing"] = np.array([3])
    assert chain.invoke_and_next() == 1


def test_switching_tasks_uses_the_current_image(coral):
    model = interpreter()
    chain = runner(coral, model)
    chain.set_image(Image.new("L", (4, 8), 7), detection=True)
    chain.invoke_all(task="detection")
    assert chain.det_scale == (1.0, 0.25)
    chain.invoke_all(task="classification")
    assert np.all(model.set_tensor.call_args[0][1] == 7)
    chain.invoke_all(task="detection")
    assert coral.common.set_resized_input.call_count == 3
    chain.set_image(Image.new("RGB", (16, 8), (10, 20, 30)))
    chain.invoke_all(task="detection")
    assert chain.det_scale == (0.25, 0.25)
    np.testing.assert_array_equal(model.set_tensor.call_args[0][1][0, 0, 0], [10, 20, 30])


@pytest.mark.parametrize("layout", ["signature", "boxes_first", "scores_first", "one_score"])
def test_detection_layouts_threshold_and_scale(coral, layout):
    boxes = np.array([[[0.25, 0.125, 0.75, 0.875], [0, 0, 1, 1]]])
    classes = np.array([[3, 7]])
    scores = np.array([[0.5, 0.2]])
    num = np.array([2.0])
    if layout == "one_score":
        boxes, classes, scores = boxes[:, :1], classes[:, :1], scores[:, :1]
        num = np.array([1.0])
    if layout in ("signature", "boxes_first"):
        outputs = {"boxes": boxes, "classes": classes, "scores": scores, "count": num}
    else:
        outputs = {"scores": scores, "boxes": boxes, "count": num, "classes": classes}
    model = interpreter(outputs=outputs)
    if layout == "signature":
        model._get_full_signature_list = Mock(return_value={
            "serve": {"outputs": {f"output_{i}": 23 - i for i in range(4)}}
        })
    chain = runner(coral, model)
    chain.invoke_all(task="detection")
    scaled = coral.BBox.return_value.scale.return_value
    scaled.map.return_value = (1, 2, 7, 6)
    assert chain.get_result(detection=True, score_threshold=0.5) == [
        sr.Object(3, 0.5, (1, 2, 7, 6))
    ]
    coral.BBox.assert_called_once_with(xmin=0.125, ymin=0.25, xmax=0.875, ymax=0.75)
    coral.BBox.return_value.scale.assert_called_once_with(8.0, 8.0)
    scaled.map.assert_called_once_with(int)


@pytest.mark.parametrize("signatures, message", [
    ({"one": {}, "two": {}}, "one signature"),
    ({"one": {"outputs": {}}}, "output_0"),
])
def test_invalid_detection_signature(coral, signatures, message):
    model = interpreter()
    model._get_full_signature_list = Mock(return_value=signatures)
    chain = runner(coral, model)
    with pytest.raises(ValueError, match=message):
        chain.get_detection_result()


@pytest.mark.parametrize("size", [-1, 0.5, 2])
def test_invalid_detection_count(coral, size):
    model = interpreter(outputs={
        "boxes": np.zeros((1, 1, 4)), "classes": np.zeros((1, 1)),
        "scores": np.ones((1, 1)), "count": np.array([size]),
    })
    with pytest.raises(ValueError, match="detection count"):
        runner(coral, model).get_detection_result()


def test_detection_rejects_unprepared_input_and_missing_outputs(coral):
    chain = runner(coral, interpreter())
    chain.invoke_all(task="classification")
    with pytest.raises(ValueError, match="task='detection'"):
        chain.get_detection_result()
    chain.invoke_all(task="detection")
    with pytest.raises(ValueError, match="four output tensors"):
        chain.get_detection_result()


def test_invalid_detection_boxes(coral):
    model = interpreter(outputs={
        "scores": np.ones((1, 1)), "boxes": np.zeros((1, 1, 3)),
        "count": np.array([1]), "classes": np.zeros((1, 1)),
    })
    with pytest.raises(ValueError, match="detection boxes"):
        runner(coral, model).get_detection_result()


@pytest.mark.parametrize("paths, exception", [
    (None, TypeError), ("model.tflite", TypeError), (Path("model.tflite"), TypeError),
    ([], ValueError), ([""], ValueError), (["a", None], ValueError),
])
def test_invalid_model_paths_are_rejected_before_runtime_imports(paths, exception):
    with pytest.raises(exception, match="model_paths"):
        SegmentsRunner(paths)


def test_missing_native_libraries_report_actionable_errors(monkeypatch):
    monkeypatch.setitem(sys.modules, "pycoral.adapters", None)
    with pytest.raises(ImportError, match="PyCoral"):
        SegmentsRunner(["model.tflite"])
    monkeypatch.setitem(sys.modules, "tflite_runtime.interpreter", None)
    with pytest.raises(ImportError, match="tflite_runtime"):
        sr._load_delegate("delegate.so", None)


def test_invalid_indices_tasks_and_results_do_not_invoke(coral):
    model = interpreter()
    chain = runner(coral, model)
    for index in (-1, 1, 0.5):
        for method in (chain.invoke_idx, chain.invoke_caching_idx, chain.set_input):
            with pytest.raises(IndexError, match="index"):
                method(index)
    with pytest.raises(ValueError, match="task"):
        chain.invoke_all(task="unexpected")
    with pytest.raises(ValueError, match="top_n"):
        chain.get_result(top_n=0)
    model.invoke.assert_not_called()
    assert not chain.executing


def test_preparation_fails_instead_of_running_a_zero_image(coral):
    with pytest.raises(ValueError, match="RGB image"):
        runner(coral, interpreter(shape=(1, 2, 4, 1)))
    chain = runner(coral, interpreter())
    invalid = Mock()
    invalid.convert.side_effect = OSError("image decode failed")
    with pytest.raises(OSError, match="image decode failed"):
        chain.set_image(invalid)
    assert chain.image is not invalid
