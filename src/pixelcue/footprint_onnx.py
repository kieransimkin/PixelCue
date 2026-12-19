"""Small offline ONNX inference adapters with one OpenCV installation.

These are independently implemented model-format transforms, not a vendored
vision framework. They follow the model authors' inference specifications:

* YOLOX: https://github.com/Megvii-BaseDetection/YOLOX/blob/main/demo/ONNXRuntime/onnx_inference.py
* RTMPose: https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/examples/onnxruntime/main.py

Only raw COCO YOLOX (P5 strides 8/16/32) and RTMPose SimCC exports with split
ratio 2 are supported. Inputs remain BGR, matching those published examples.
No downloads, model cache configuration or image writes occur in this module.
"""

from __future__ import annotations

import re

import numpy as np


def _nchw(image):
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)


class _OnnxSession:
    def __init__(self, path, *, model_input_size, device="cpu"):
        import onnxruntime as ort

        if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::\d+)?", device):
            raise ValueError("ONNX device must be cpu, cuda or cuda:<device number>")
        self.size = tuple(model_input_size)  # WIDTH, HEIGHT for both adapters.
        if len(self.size) != 2 or any(type(d) is not int or d <= 0 for d in self.size):
            raise ValueError("Model input size must be two positive integers")
        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDAExecutionProvider is unavailable in ONNX Runtime")
            device_id = int(device.partition(":")[2] or 0)
            providers = [("CUDAExecutionProvider", {"device_id": device_id})]
        self.session = ort.InferenceSession(str(path), providers=providers)
        if device.startswith("cuda") and "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("ONNX Runtime did not activate CUDAExecutionProvider")
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != "tensor(float)":
            raise ValueError("Supported ONNX exports require one float32 NCHW image input")
        self.input_name = inputs[0].name

    def _run(self, image):
        return self.session.run(None, {self.input_name: _nchw(image)})


class YoloXSession(_OnnxSession):
    """Raw 80-class COCO YOLOX with class-aware suppression in source pixels."""

    def __init__(self, path, *, model_input_size=(640, 640), device="cpu",
                 score_threshold=0.3, nms_threshold=0.45):
        super().__init__(path, model_input_size=model_input_size, device=device)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        width, height = self.size
        if width % 32 or height % 32:
            raise ValueError("YOLOX input width and height must be multiples of 32")
        centres, steps = [], []
        for stride in (8, 16, 32):
            yy, xx = np.indices((height // stride, width // stride))
            centres.append(np.column_stack((xx.ravel(), yy.ravel())))
            steps.append(np.full((xx.size, 1), stride))
        self.grid = np.concatenate(centres).astype(np.float32)
        self.strides = np.concatenate(steps).astype(np.float32)

    def __call__(self, image):
        import cv2

        height, width = image.shape[:2]
        target_w, target_h = self.size
        ratio = min(target_w / width, target_h / height)
        resized_w, resized_h = max(1, int(width * ratio)), max(1, int(height * ratio))
        letterbox = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        letterbox[:resized_h, :resized_w] = cv2.resize(
            image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR,
        )
        outputs = self._run(letterbox)
        if len(outputs) != 1:
            raise ValueError("YOLOX requires one raw prediction tensor")
        raw = np.asarray(outputs[0], dtype=np.float64)
        if raw.shape != (1, len(self.grid), 85) or not np.isfinite(raw).all():
            raise ValueError("YOLOX returned an incompatible or non-finite raw COCO tensor")
        predictions = raw[0]
        probabilities = predictions[:, 4:]
        if np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError("YOLOX raw objectness and class scores must be in [0,1]")
        centres = (predictions[:, :2] + self.grid) * self.strides
        try:
            with np.errstate(over="raise", invalid="raise"):
                extents = np.exp(predictions[:, 2:4]) * self.strides
        except FloatingPointError as error:
            raise ValueError("YOLOX box sizes overflowed during decoding") from error
        boxes = np.concatenate((centres - extents / 2, centres + extents / 2), axis=1) / ratio
        boxes = np.clip(boxes, [0, 0, 0, 0], [width, height, width, height])
        scores = predictions[:, 4:5] * predictions[:, 5:]
        valid_area = np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
        kept_boxes, kept_classes = [], []
        for category in range(80):
            indices = np.flatnonzero(valid_area & (scores[:, category] > self.score_threshold))
            if not len(indices):
                continue
            # Bound unusually noisy/malformed model output before NMS work.
            if len(indices) > 10000:
                raise ValueError("YOLOX produced more than 10000 candidate boxes for one class")
            selected = boxes[indices]
            xywh = np.column_stack((selected[:, :2], selected[:, 2:] - selected[:, :2]))
            keep = np.asarray(cv2.dnn.NMSBoxes(
                xywh.tolist(), scores[indices, category].tolist(),
                self.score_threshold, self.nms_threshold,
            ), dtype=np.int64).reshape(-1)
            for local_index in keep:
                kept_boxes.append(selected[local_index])
                kept_classes.append(category)
        return (np.asarray(kept_boxes, dtype=float).reshape(-1, 4),
                np.asarray(kept_classes, dtype=np.int64))


class RTMPoseSession(_OnnxSession):
    """Top-down RTMPose SimCC: aspect-preserving padded crop and source recovery.

    The confidence is the smaller maximum of the two axis responses, as in the
    official OpenMMLab ONNX example. No additional sigmoid/softmax is applied.
    """

    def __call__(self, image, *, bboxes):
        import cv2

        if not bboxes:
            raise ValueError("RTMPose requires explicit subject boxes")
        width, height = self.size
        all_points, all_scores = [], []
        for box in bboxes:
            box = np.asarray(box, dtype=float)
            if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                raise ValueError("RTMPose subject boxes must have positive finite dimensions")
            centre = (box[:2] + box[2:]) / 2
            extent = (box[2:] - box[:2]) * 1.25
            # Extend the shorter dimension to the network aspect ratio.
            unit = max(extent[0] / width, extent[1] / height)
            extent = np.array([width, height], dtype=float) * unit
            origin = centre - extent / 2
            scale = 1 / unit
            transform = np.array([[scale, 0, -origin[0] * scale],
                                  [0, scale, -origin[1] * scale]], dtype=np.float32)
            crop = cv2.warpAffine(
                image, transform, (width, height), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
            ).astype(np.float32)
            crop -= np.array([123.675, 116.28, 103.53], dtype=np.float32)
            crop /= np.array([58.395, 57.12, 57.375], dtype=np.float32)
            outputs = self._run(crop)
            if len(outputs) != 2:
                raise ValueError("RTMPose requires x and y SimCC output tensors")
            x_axis, y_axis = (np.asarray(output, dtype=float) for output in outputs)
            if (x_axis.ndim != 3 or y_axis.ndim != 3 or x_axis.shape[:2] != y_axis.shape[:2]
                    or x_axis.shape[0] != 1 or x_axis.shape[2] != width * 2
                    or y_axis.shape[2] != height * 2 or not np.isfinite(x_axis).all()
                    or not np.isfinite(y_axis).all()):
                raise ValueError("RTMPose returned incompatible or non-finite SimCC tensors (split ratio must be 2)")
            x_index = np.argmax(x_axis[0], axis=1)
            y_index = np.argmax(y_axis[0], axis=1)
            scores = np.minimum(x_axis[0].max(axis=1), y_axis[0].max(axis=1))
            points = np.column_stack((x_index, y_index)).astype(float) * (unit / 2) + origin
            points[scores <= 0] = -1
            all_points.append(points)
            all_scores.append(scores)
        return np.stack(all_points), np.stack(all_scores)
