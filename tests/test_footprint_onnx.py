"""Numerical model-format tests and an optional real local ONNX smoke test.

Fixtures contain original constant tensors, not downloaded/trained weights.
"""

from types import SimpleNamespace
import sys

import numpy as np
import pytest

from pixelcue.footprint_onnx import RTMPoseSession, YoloXSession


@pytest.fixture
def ort_stub(monkeypatch):
    state = SimpleNamespace(
        outputs=[], inputs=[], constructor_calls=[], available=["CPUExecutionProvider", "CUDAExecutionProvider"],
        activated=None, input_type="tensor(float)",
    )

    class Session:
        def __init__(self, path, *, providers):
            state.constructor_calls.append((path, providers))
            self.providers = [entry[0] if isinstance(entry, tuple) else entry for entry in providers]

        def get_inputs(self):
            return [SimpleNamespace(name="image", type=state.input_type)]

        def get_providers(self):
            return state.activated if state.activated is not None else self.providers

        def run(self, outputs, inputs):
            state.inputs.append(inputs["image"])
            return state.outputs

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        InferenceSession=Session, get_available_providers=lambda: state.available,
    ))
    return state


def _yolo_tensor():
    raw = np.zeros((1, 21, 85), dtype=np.float32)  # 32px P5: 4*4 + 2*2 + 1.
    # Three grid cells describe the same target-space box [12,4,20,12].
    raw[0, 0, :5] = [2, 1, 0, 0, .9]
    raw[0, 0, 5] = .8
    raw[0, 1, :5] = [1, 1, 0, 0, .9]
    raw[0, 1, 5] = .7  # Weaker same-class duplicate must disappear.
    raw[0, 2, :5] = [0, 1, 0, 0, .9]
    raw[0, 2, 5+16] = .95  # Different class remains after class-aware NMS.
    return raw


def test_yolox_letterbox_bgr_grid_inverse_and_class_aware_nms(ort_stub):
    ort_stub.outputs = [_yolo_tensor()]
    model = YoloXSession("synthetic.onnx", model_input_size=(32, 32))
    image = np.full((32, 64, 3), [10, 20, 30], dtype=np.uint8)
    boxes, classes = model(image)
    assert classes.tolist() == [0, 16]
    np.testing.assert_allclose(boxes, [[24, 8, 40, 24], [24, 8, 40, 24]])
    tensor = ort_stub.inputs[0]
    assert tensor.shape == (1, 3, 32, 32)
    assert tensor.dtype == np.float32
    np.testing.assert_array_equal(tensor[0, :, 0, 0], [10, 20, 30])
    np.testing.assert_array_equal(tensor[0, :, 24, 0], [114, 114, 114])


def test_yolox_empty_predictions_remain_empty(ort_stub):
    ort_stub.outputs = [np.zeros((1, 21, 85), dtype=np.float32)]
    model = YoloXSession("synthetic.onnx", model_input_size=(32, 32))
    boxes, classes = model(np.zeros((32, 32, 3), dtype=np.uint8))
    assert boxes.shape == (0, 4)
    assert classes.shape == (0,)


@pytest.mark.parametrize("failure", ["shape", "nonfinite", "probability"])
def test_yolox_invalid_export_outputs_fail_explicitly(ort_stub, failure):
    raw = _yolo_tensor()
    if failure == "shape":
        raw = raw[:, :-1]
    elif failure == "nonfinite":
        raw[0, 0, 0] = np.inf
    else:
        raw[0, 0, 5] = 1.1
    ort_stub.outputs = [raw]
    model = YoloXSession("synthetic.onnx", model_input_size=(32, 32))
    with pytest.raises(ValueError):
        model(np.zeros((32, 32, 3), dtype=np.uint8))


def test_rtmpose_nonsquare_affine_inverse_bgr_normalization_and_scores(ort_stub):
    x_axis = np.zeros((1, 3, 64), dtype=np.float32)
    y_axis = np.zeros((1, 3, 128), dtype=np.float32)
    x_axis[0, 0, 32], y_axis[0, 0, 64] = .9, .6
    x_axis[0, 1, 16], y_axis[0, 1, 32] = .4, .8
    ort_stub.outputs = [x_axis, y_axis]
    model = RTMPoseSession("synthetic.onnx", model_input_size=(32, 64))
    yy, xx = np.indices((128, 128), dtype=np.uint8)
    image = np.stack((xx, yy, np.full_like(xx, 100)), axis=2)
    points, scores = model(image, bboxes=[[20, 10, 60, 50]])
    # Bbox40x40 -> padded50x50 -> aspect-expanded50x100, origin(15,-20).
    np.testing.assert_allclose(points[0, :2], [[40, 30], [27.5, 5]])
    np.testing.assert_allclose(scores[0], [.6, .4, 0])
    np.testing.assert_array_equal(points[0, 2], [-1, -1])
    tensor = ort_stub.inputs[0]
    assert tensor.shape == (1, 3, 64, 32)
    expected = (np.array([40, 30, 100]) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    np.testing.assert_allclose(tensor[0, :, 32, 16], expected, atol=1e-6)
    # The crop extends above the frame: zero border, then model normalization.
    border = -np.array([123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    np.testing.assert_allclose(tensor[0, :, 0, 0], border, atol=1e-6)


def test_rtmpose_keeps_each_bbox_coordinate_system_independent(ort_stub):
    x_axis = np.zeros((1, 1, 64), dtype=np.float32)
    y_axis = np.zeros_like(x_axis)
    x_axis[0, 0, 32] = y_axis[0, 0, 32] = .8
    ort_stub.outputs = [x_axis, y_axis]
    model = RTMPoseSession("synthetic.onnx", model_input_size=(32, 32))
    points, _ = model(np.zeros((128, 128, 3), dtype=np.uint8),
                      bboxes=[[20, 10, 60, 50], [60, 50, 100, 90]])
    np.testing.assert_allclose(points[:, 0], [[40, 30], [80, 70]])
    assert len(ort_stub.inputs) == 2


def test_rtmpose_requires_explicit_boxes_and_split_ratio_two(ort_stub):
    model = RTMPoseSession("synthetic.onnx", model_input_size=(32, 32))
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="explicit subject boxes"):
        model(image, bboxes=[])
    ort_stub.outputs = [np.zeros((1, 1, 32)), np.zeros((1, 1, 32))]
    with pytest.raises(ValueError, match="split ratio must be 2"):
        model(image, bboxes=[[0, 0, 32, 32]])


def test_explicit_cpu_cuda_device_selection_and_provider_failure(ort_stub):
    YoloXSession("synthetic.onnx", model_input_size=(32, 32), device="cpu")
    YoloXSession("synthetic.onnx", model_input_size=(32, 32), device="cuda:2")
    assert ort_stub.constructor_calls[0][1] == ["CPUExecutionProvider"]
    assert ort_stub.constructor_calls[1][1] == [("CUDAExecutionProvider", {"device_id": 2})]
    ort_stub.activated = ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match="did not activate"):
        YoloXSession("synthetic.onnx", model_input_size=(32, 32), device="cuda")


def test_unsupported_input_dtype_is_explicit(ort_stub):
    ort_stub.input_type = "tensor(float16)"
    with pytest.raises(ValueError, match="float32 NCHW"):
        RTMPoseSession("synthetic.onnx", model_input_size=(32, 32))


def test_real_onnx_runtime_with_local_constant_graphs(tmp_path):
    """Actual runtime execution, no mocks, pretrained weights or network access."""
    onnx = pytest.importorskip("onnx", reason="Optional local ONNX graph interface check")
    ort = pytest.importorskip("onnxruntime")
    from pixelcue.footprint_pose import make_pose_backend

    directory = tmp_path / "models" / "footprints"
    directory.mkdir(parents=True)

    def write_graph(name, tensors):
        nodes, outputs = [], []
        for index, tensor in enumerate(tensors):
            output_name = f"output_{index}"
            nodes.append(onnx.helper.make_node(
                "Constant", [], [output_name], value=onnx.numpy_helper.from_array(tensor),
            ))
            outputs.append(onnx.helper.make_tensor_value_info(output_name, onnx.TensorProto.FLOAT, tensor.shape))
        graph = onnx.helper.make_graph(nodes, "pixelcue_synthetic_interface", [
            onnx.helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT, [1, 3, 32, 32]),
        ], outputs)
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        model.ir_version = 10
        onnx.checker.check_model(model)
        onnx.save(model, directory / f"{name}.onnx")

    write_graph("detector", [_yolo_tensor()])
    for name, count in (("human_pose", 26), ("animal_pose", 17)):
        x_axis, y_axis = np.zeros((1, count, 64), dtype=np.float32), np.zeros((1, count, 64), dtype=np.float32)
        x_axis[:, :, 32], y_axis[:, :, 32] = .9, .8
        write_graph(name, [x_axis, y_axis])
    backend = make_pose_backend("auto", models_dir=directory.parent, model_paths={
        "detector_input_size": "32x32", "human_input_size": "32x32", "animal_input_size": "32x32",
    })
    try:
        subjects = backend.infer(np.zeros((64, 64, 3), dtype=np.uint8))
        assert [subject["subject_type"] for subject in subjects] == ["human", "quadruped"]
        assert [len(subject["feet"]) for subject in subjects] == [2, 4]
        assert subjects[0]["feet"][0]["confidence"] == pytest.approx(.8)
        assert backend.metadata["runtime_versions"]["onnxruntime"] == ort.__version__
        assert len(backend.metadata["model_sha256"]) == 3
        assert backend.detector.session.get_providers() == ["CPUExecutionProvider"]
    finally:
        backend.close()
